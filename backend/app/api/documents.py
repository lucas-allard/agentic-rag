"""API endpoints for documents and ingestion."""

import logging
import uuid
from pathlib import Path

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException
from fastapi.responses import FileResponse
from sqlalchemy import select, func
from sqlalchemy.ext.asyncio import AsyncSession

from pydantic import BaseModel
from app.config import settings
from app.database import get_session
from app.models.document import Document

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/documents", tags=["Documents"])


class IngestRequest(BaseModel):
    """Payload to trigger ingestion."""
    directory_path: str = "data/documents"


async def background_ingestion(directory_path: str):
    """Background task that runs the ingestion pipeline."""
    logger.info("Starting background ingestion for directory: %s", directory_path)

    from app.ingestion.service import sync_directory_documents
    from app.services.azure_openai import get_azure_embeddings_model
    from app.database import async_session

    try:
        embedder = get_azure_embeddings_model()
        async with async_session() as session:
            summary = await sync_directory_documents(
                session,
                directory_path,
                embedder=embedder,
            )
            logger.info(
                "Background ingestion completed: added=%s updated=%s reactivated=%s archived=%s skipped=%s",
                summary.added,
                summary.updated,
                summary.reactivated,
                summary.archived,
                summary.skipped,
            )

    except Exception as exc:
        logger.error("Ingestion failed: %s", str(exc))


@router.post("/ingest")
async def trigger_ingestion(
    request: IngestRequest, 
    background_tasks: BackgroundTasks
):
    """Trigger the ingestion of documents from a local directory."""
    background_tasks.add_task(background_ingestion, request.directory_path)
    return {"status": "accepted", "message": f"Ingestion started for {request.directory_path}"}


@router.get("")
async def list_documents(
    skip: int = 0, 
    limit: int = 100, 
    session: AsyncSession = Depends(get_session)
):
    """List all indexed documents."""
    query = (
        select(Document)
        .where(Document.is_active.is_(True))
        .order_by(Document.created_at.desc())
        .offset(skip)
        .limit(limit)
    )
    result = await session.execute(query)
    documents = result.scalars().all()
    
    # Count total
    count_query = select(func.count(Document.id)).where(Document.is_active.is_(True))
    total = await session.execute(count_query)
    
    return {
        "total": total.scalar(),
        "items": [
            {
                "id": str(doc.id),
                "filename": doc.filename,
                "reference": doc.reference,
                "report_date": doc.report_date.isoformat() if doc.report_date else None,
                "client": doc.client,
                "sinister_type": doc.sinister_type,
                "machine": doc.machine,
                "page_count": doc.page_count,
            }
            for doc in documents
        ]
    }


@router.get("/{document_id}/file")
async def open_document_file(document_id: str, session: AsyncSession = Depends(get_session)):
    """Open a stored PDF file after validating it remains under the configured root."""
    stmt = select(Document).where(Document.id == uuid.UUID(document_id))
    result = await session.execute(stmt)
    document = result.scalar_one_or_none()
    if not document:
        raise HTTPException(status_code=404, detail="Document not found")

    document_path = Path(document.filepath).resolve()
    root_path = Path(settings.documents_root).resolve()
    try:
        document_path.relative_to(root_path)
    except ValueError as exc:
        logger.warning("Blocked file access outside documents root: %s", document_path)
        raise HTTPException(status_code=404, detail="Document file not found") from exc

    if not document_path.exists() or not document_path.is_file():
        raise HTTPException(status_code=404, detail="Document file not found")

    return FileResponse(
        document_path,
        media_type="application/pdf",
        filename=document.filename,
    )
