"""PostgreSQL vector store operations using SQLAlchemy and pgvector."""

import logging
from datetime import date
from typing import Sequence

from sqlalchemy import Select, func, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from app.agent.state import RetrievedDocument
from app.ingestion.metadata import parse_report_date
from app.models.chunk import Chunk
from app.models.document import Document
from app.services.citation import normalize_excerpt

logger = logging.getLogger(__name__)


def _parse_date_filter(value: str | None) -> date | None:
    parsed, _ = parse_report_date(value)
    return parsed


def _apply_document_filters(stmt: Select, filters: dict | None) -> Select:
    """Apply document-level filters to a select statement."""
    if not filters:
        return stmt.join(Document, Chunk.document_id == Document.id).where(
            Document.is_active.is_(True)
        )

    stmt = stmt.join(Document, Chunk.document_id == Document.id)
    stmt = stmt.where(Document.is_active.is_(True))
    if filters.get("reference"):
        stmt = stmt.where(Document.reference == filters["reference"])
    if filters.get("client"):
        stmt = stmt.where(func.lower(Document.client).contains(filters["client"].lower()))
    if filters.get("machine"):
        stmt = stmt.where(func.lower(Document.machine).contains(filters["machine"].lower()))
    if filters.get("sinister_type"):
        stmt = stmt.where(
            func.lower(Document.sinister_type).contains(filters["sinister_type"].lower())
        )
    if date_from := _parse_date_filter(filters.get("date_from")):
        stmt = stmt.where(Document.report_date >= date_from)
    if date_to := _parse_date_filter(filters.get("date_to")):
        stmt = stmt.where(Document.report_date <= date_to)
    return stmt


def _document_to_retrieved(doc: Document, representative_chunk: Chunk | None) -> RetrievedDocument:
    """Build a ``RetrievedDocument`` from a document and a representative parent chunk."""
    content = representative_chunk.content if representative_chunk else ""
    return RetrievedDocument(
        chunk_id=str(representative_chunk.id) if representative_chunk else "",
        parent_chunk_id=str(representative_chunk.id) if representative_chunk else None,
        content=content,
        parent_content=content or None,
        document_id=str(doc.id),
        filename=doc.filename,
        reference=doc.reference,
        page_start=representative_chunk.page_start if representative_chunk else None,
        page_end=representative_chunk.page_end if representative_chunk else None,
        section=representative_chunk.section if representative_chunk else None,
        score=1.0,
        excerpt=normalize_excerpt(content),
        open_url=f"/api/documents/{doc.id}/file",
    )


async def semantic_search(
    session: AsyncSession,
    query_embedding: list[float],
    top_k: int = 20,
    filters: dict | None = None,
) -> list[tuple[Chunk, float]]:
    """Perform a semantic search using pgvector cosine distance.

    Args:
        session: DB session.
        query_embedding: The vector embedding of the query.
        top_k: Number of results to return.
        filters: Optional metadata filters.

    Returns:
        List of tuples (Chunk, distance_score).
        A lower distance_score means higher similarity.
    """
    stmt = select(Chunk, Chunk.embedding.cosine_distance(query_embedding).label("distance"))
    stmt = stmt.where(Chunk.is_parent.is_(False))
    stmt = _apply_document_filters(stmt, filters)
    stmt = stmt.order_by("distance").limit(top_k)
    stmt = stmt.options(selectinload(Chunk.document))

    result = await session.execute(stmt)
    return [(row.Chunk, float(row.distance)) for row in result]


async def full_text_search(
    session: AsyncSession,
    query: str,
    top_k: int = 20,
    filters: dict | None = None,
) -> list[tuple[Chunk, float]]:
    """Perform a full-text search using PostgreSQL tsvector.

    Args:
        session: DB session.
        query: The text query.
        top_k: Number of results to return.
        filters: Optional metadata filters.

    Returns:
        List of tuples (Chunk, rank_score).
        A higher rank_score means higher relevance.
    """
    words = [w for w in query.split() if w.isalnum()]
    if not words:
        return []

    ts_query = func.plainto_tsquery("french", query)
    rank_col = func.ts_rank(Chunk.search_vector, ts_query).label("rank")
    stmt = select(Chunk, rank_col)
    stmt = stmt.where(Chunk.search_vector.op("@@")(ts_query))
    stmt = stmt.where(Chunk.is_parent.is_(False))
    stmt = _apply_document_filters(stmt, filters)
    stmt = stmt.order_by(rank_col.desc()).limit(top_k)
    stmt = stmt.options(selectinload(Chunk.document))

    result = await session.execute(stmt)
    return [(row.Chunk, float(row.rank)) for row in result]


async def fetch_parent_chunks(
    session: AsyncSession,
    child_chunks: Sequence[Chunk],
) -> dict[str, Chunk]:
    """Fetch the parent chunks for a given list of child chunks.

    Args:
        session: DB session.
        child_chunks: The child chunks retrieved from search.

    Returns:
        Dictionary mapping parent_id to the parent Chunk object.
    """
    parent_ids = list({str(c.parent_id) for c in child_chunks if c.parent_id})
    if not parent_ids:
        return {}

    stmt = select(Chunk).where(Chunk.id.in_(parent_ids)).options(selectinload(Chunk.document))
    result = await session.execute(stmt)
    parents = result.scalars().all()
    return {str(p.id): p for p in parents}


async def metadata_search(
    session: AsyncSession,
    filters: dict,
    top_k: int = 10,
) -> list[RetrievedDocument]:
    """Perform a document-first search using only structured metadata filters."""
    stmt = select(Document).where(Document.is_active.is_(True))
    if filters.get("reference"):
        stmt = stmt.where(Document.reference == filters["reference"])
    if filters.get("client"):
        stmt = stmt.where(func.lower(Document.client).contains(filters["client"].lower()))
    if filters.get("machine"):
        stmt = stmt.where(func.lower(Document.machine).contains(filters["machine"].lower()))
    if filters.get("sinister_type"):
        stmt = stmt.where(
            func.lower(Document.sinister_type).contains(filters["sinister_type"].lower())
        )
    if date_from := _parse_date_filter(filters.get("date_from")):
        stmt = stmt.where(Document.report_date >= date_from)
    if date_to := _parse_date_filter(filters.get("date_to")):
        stmt = stmt.where(Document.report_date <= date_to)

    stmt = stmt.order_by(Document.report_date.desc().nullslast(), Document.created_at.desc()).limit(
        top_k
    )
    doc_result = await session.execute(stmt)
    documents = list(doc_result.scalars().all())
    if not documents:
        return []

    doc_ids = [doc.id for doc in documents]
    chunk_stmt = (
        select(Chunk)
        .where(Chunk.document_id.in_(doc_ids))
        .where(Chunk.is_parent.is_(True))
        .options(selectinload(Chunk.document))
        .order_by(Chunk.document_id, Chunk.chunk_index.asc())
    )
    chunk_result = await session.execute(chunk_stmt)
    parent_chunks = list(chunk_result.scalars().all())
    chunk_by_doc: dict[str, Chunk] = {}
    for chunk in parent_chunks:
        chunk_by_doc.setdefault(str(chunk.document_id), chunk)

    return [
        _document_to_retrieved(doc, chunk_by_doc.get(str(doc.id)))
        for doc in documents
    ]
