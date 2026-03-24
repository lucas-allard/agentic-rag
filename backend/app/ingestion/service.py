"""Shared ingestion service for document indexing."""

import logging
import uuid
from dataclasses import dataclass
from pathlib import Path

from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.ingestion.chunker import create_parent_child_chunks
from app.ingestion.loader import LoadedDocument, load_pdf
from app.ingestion.metadata import extract_all_metadata, parse_report_date
from app.models.chunk import Chunk
from app.models.document import Document
from app.services.azure_openai import get_azure_embeddings_model
from app.services.citation import normalize_excerpt

logger = logging.getLogger(__name__)


@dataclass
class IngestionResult:
    """Structured result for a successfully ingested document."""

    document_id: str
    filename: str
    parent_chunk_count: int
    child_chunk_count: int
    is_scanned: bool


@dataclass
class SyncSummary:
    """Aggregate result for a directory synchronization pass."""

    added: int = 0
    updated: int = 0
    reactivated: int = 0
    archived: int = 0
    skipped: int = 0


def _apply_document_record(target: Document, source: Document) -> None:
    """Copy the canonical document fields from a freshly built record into an existing row."""
    target.filename = source.filename
    target.filepath = source.filepath
    target.file_hash = source.file_hash
    target.page_count = source.page_count
    target.is_scanned = source.is_scanned
    target.reference = source.reference
    target.report_date = source.report_date
    target.client = source.client
    target.sinister_type = source.sinister_type
    target.machine = source.machine
    target.expert = source.expert
    target.extra_metadata = source.extra_metadata


def _build_chunk_models(document_id: uuid.UUID, loaded_doc: LoadedDocument) -> tuple[list[Chunk], list[Chunk]]:
    """Build parent/child chunk models for a document."""
    parent_data, child_data = create_parent_child_chunks(loaded_doc.raw_pages)
    parent_models = [
        Chunk(
            id=uuid.UUID(parent.id),
            document_id=document_id,
            is_parent=True,
            content=parent.content,
            token_count=parent.token_count,
            page_start=parent.page_start,
            page_end=parent.page_end,
            section=parent.section,
            chunk_index=parent.chunk_index,
        )
        for parent in parent_data
    ]
    child_models = [
        Chunk(
            id=uuid.UUID(child.id),
            document_id=document_id,
            parent_id=uuid.UUID(child.parent_id) if child.parent_id else None,
            is_parent=False,
            content=child.content,
            token_count=child.token_count,
            page_start=child.page_start,
            page_end=child.page_end,
            section=child.section,
            chunk_index=child.chunk_index,
        )
        for child in child_data
    ]
    return parent_models, child_models


async def _persist_chunk_models(
    session: AsyncSession,
    document_id: uuid.UUID,
    loaded_doc: LoadedDocument,
    *,
    embedder=None,
) -> tuple[int, int]:
    """Persist the chunk hierarchy and compute embeddings for child chunks."""
    embedder = embedder or get_azure_embeddings_model()
    parent_models, child_models = _build_chunk_models(document_id, loaded_doc)

    if child_models:
        embeddings = await embedder.aembed_documents([chunk.content for chunk in child_models])
        for chunk_model, embedding in zip(child_models, embeddings, strict=False):
            chunk_model.embedding = embedding

    session.add_all(parent_models)
    session.add_all(child_models)
    await session.flush()
    return len(parent_models), len(child_models)


def build_document_record(loaded_doc: LoadedDocument, metadata_dict: dict) -> Document:
    """Build a ``Document`` ORM instance from loader and metadata outputs."""
    report_date, report_date_raw = parse_report_date(metadata_dict.get("report_date"))
    extra_metadata = {
        key: value
        for key, value in metadata_dict.items()
        if key
        not in {
            "reference",
            "report_date",
            "report_date_raw",
            "client",
            "sinister_type",
            "machine",
            "expert",
        }
        and value is not None
    }
    if not report_date_raw and metadata_dict.get("report_date_raw"):
        report_date_raw = metadata_dict["report_date_raw"]
    if report_date_raw:
        extra_metadata["report_date_raw"] = report_date_raw

    return Document(
        filename=loaded_doc.filename,
        filepath=loaded_doc.filepath,
        file_hash=loaded_doc.file_hash,
        page_count=loaded_doc.page_count,
        is_scanned=loaded_doc.is_scanned,
        reference=metadata_dict.get("reference"),
        report_date=report_date,
        client=metadata_dict.get("client"),
        sinister_type=metadata_dict.get("sinister_type"),
        machine=metadata_dict.get("machine"),
        expert=metadata_dict.get("expert"),
        extra_metadata=extra_metadata,
    )


def build_source_excerpt(content: str) -> str:
    """Build a UI-friendly source excerpt from chunk text."""
    return normalize_excerpt(content)


async def ingest_loaded_document(
    session: AsyncSession,
    loaded_doc: LoadedDocument,
    *,
    embedder=None,
) -> IngestionResult:
    """Persist one loaded document and its chunks in a single transaction."""
    full_text = "\n".join(page["text"] for page in loaded_doc.raw_pages)
    first_pages_text = "\n".join(page["text"] for page in loaded_doc.raw_pages[:2])
    metadata_dict = await extract_all_metadata(
        full_text,
        loaded_doc.filename,
        first_pages_text=first_pages_text,
    )
    db_doc = build_document_record(loaded_doc, metadata_dict)
    session.add(db_doc)
    await session.flush()
    parent_count, child_count = await _persist_chunk_models(
        session,
        db_doc.id,
        loaded_doc,
        embedder=embedder,
    )

    logger.info(
        "Ingested %s with %d parent chunks and %d child chunks",
        loaded_doc.filename,
        parent_count,
        child_count,
    )
    return IngestionResult(
        document_id=str(db_doc.id),
        filename=loaded_doc.filename,
        parent_chunk_count=parent_count,
        child_chunk_count=child_count,
        is_scanned=loaded_doc.is_scanned,
    )


async def ingest_pdf_file(session: AsyncSession, filepath: str | Path, *, embedder=None) -> IngestionResult:
    """Load and ingest a PDF file in one operation."""
    loaded_doc = load_pdf(filepath)
    return await ingest_loaded_document(session, loaded_doc, embedder=embedder)


async def replace_loaded_document(
    session: AsyncSession,
    db_doc: Document,
    loaded_doc: LoadedDocument,
    *,
    embedder=None,
) -> IngestionResult:
    """Replace an existing document's chunks in place while preserving its ID."""
    embedder = embedder or get_azure_embeddings_model()
    full_text = "\n".join(page["text"] for page in loaded_doc.raw_pages)
    first_pages_text = "\n".join(page["text"] for page in loaded_doc.raw_pages[:2])
    metadata_dict = await extract_all_metadata(
        full_text,
        loaded_doc.filename,
        first_pages_text=first_pages_text,
    )
    refreshed_record = build_document_record(loaded_doc, metadata_dict)
    _apply_document_record(db_doc, refreshed_record)
    db_doc.is_active = True
    await session.flush()

    await session.execute(delete(Chunk).where(Chunk.document_id == db_doc.id))
    await session.flush()

    parent_count, child_count = await _persist_chunk_models(
        session,
        db_doc.id,
        loaded_doc,
        embedder=embedder,
    )

    logger.info(
        "Replaced %s with %d parent chunks and %d child chunks",
        loaded_doc.filename,
        parent_count,
        child_count,
    )
    return IngestionResult(
        document_id=str(db_doc.id),
        filename=loaded_doc.filename,
        parent_chunk_count=parent_count,
        child_chunk_count=child_count,
        is_scanned=loaded_doc.is_scanned,
    )


async def sync_directory_documents(
    session: AsyncSession,
    directory_path: str | Path,
    *,
    embedder=None,
    archive_missing: bool = True,
) -> SyncSummary:
    """Synchronize a directory into the database without losing document identity."""
    from app.ingestion.loader import load_directory

    embedder = embedder or get_azure_embeddings_model()
    abs_dir = Path(directory_path).resolve()
    loaded_docs = load_directory(abs_dir)
    summary = SyncSummary()

    stmt = select(Document)
    result = await session.execute(stmt)
    existing_docs = result.scalars().all()
    existing_by_path = {str(Path(doc.filepath).resolve()): doc for doc in existing_docs}
    existing_by_hash = {doc.file_hash: doc for doc in existing_docs}
    seen_document_ids: set[uuid.UUID] = set()

    for loaded_doc in loaded_docs:
        existing_doc = existing_by_path.get(loaded_doc.filepath) or existing_by_hash.get(
            loaded_doc.file_hash
        )
        if existing_doc is None:
            result = await ingest_loaded_document(session, loaded_doc, embedder=embedder)
            summary.added += 1
            seen_document_ids.add(uuid.UUID(result.document_id))
            await session.commit()
            continue

        previous_active = existing_doc.is_active
        previous_path = str(Path(existing_doc.filepath).resolve())
        previous_hash = existing_doc.file_hash
        metadata_dict = await extract_all_metadata(
            "\n".join(page["text"] for page in loaded_doc.raw_pages),
            loaded_doc.filename,
            first_pages_text="\n".join(page["text"] for page in loaded_doc.raw_pages[:2]),
        )
        refreshed_record = build_document_record(loaded_doc, metadata_dict)
        changed = any(
            getattr(existing_doc, field_name) != getattr(refreshed_record, field_name)
            for field_name in (
                "filename",
                "filepath",
                "file_hash",
                "page_count",
                "is_scanned",
                "reference",
                "report_date",
                "client",
                "sinister_type",
                "machine",
                "expert",
                "extra_metadata",
            )
        )

        _apply_document_record(existing_doc, refreshed_record)
        existing_doc.is_active = True
        seen_document_ids.add(existing_doc.id)

        reactivated = not previous_active

        if previous_hash != loaded_doc.file_hash:
            await session.flush()
            await session.execute(delete(Chunk).where(Chunk.document_id == existing_doc.id))
            await session.flush()
            await _persist_chunk_models(
                session,
                existing_doc.id,
                loaded_doc,
                embedder=embedder,
            )
            summary.updated += 1
        elif previous_path != loaded_doc.filepath or changed:
            summary.updated += 1
        else:
            summary.skipped += 1

        if reactivated:
            summary.reactivated += 1

        await session.commit()

    if archive_missing:
        for existing_doc in existing_docs:
            if existing_doc.id not in seen_document_ids and existing_doc.is_active:
                existing_doc.is_active = False
                summary.archived += 1
        if summary.archived:
            await session.commit()

    return summary
