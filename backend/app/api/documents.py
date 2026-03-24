"""API endpoints for documents and ingestion."""

import logging
import uuid
from fastapi import APIRouter, Depends, HTTPException, BackgroundTasks
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, func

from pydantic import BaseModel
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
    
    from app.ingestion.loader import load_directory
    from app.ingestion.chunker import create_parent_child_chunks
    from app.ingestion.metadata import extract_all_metadata
    from app.services.azure_openai import get_azure_embeddings_model
    from app.models.chunk import Chunk
    from app.models.document import Document
    from app.database import async_session
    from pathlib import Path

    try:
        # 1. Load Documents
        logger.info("Loading documents...")
        raw_docs = load_directory(Path(directory_path))
        if not raw_docs:
            logger.info("No PDF documents found in %s", directory_path)
            return
            
        embedder = get_azure_embeddings_model()
        
        async with async_session() as session:
            for loaded_doc in raw_docs:
                logger.info("Processing document: %s", loaded_doc.filename)
                
                full_text = "\n".join([p["text"] for p in loaded_doc.raw_pages])
                
                if loaded_doc.is_scanned:
                    logger.warning("Document %s appears to be scanned. OCR not implemented yet.", loaded_doc.filename)
                
                # 2. Extract Metadata (slow because of LLM call, but we are in background)
                logger.info("Extracting metadata for %s...", loaded_doc.filename)
                metadata_dict = await extract_all_metadata(full_text, loaded_doc.filename)
                
                # Create the DB document
                db_doc = Document(
                    filename=loaded_doc.filename,
                    filepath=loaded_doc.filepath,
                    file_hash=loaded_doc.file_hash,
                    page_count=loaded_doc.page_count,
                    reference=metadata_dict.get("reference"),
                    client=metadata_dict.get("client"),
                    sinister_type=metadata_dict.get("sinister_type"),
                    machine=metadata_dict.get("machine"),
                    # We might want to parse date from string to date, but if it's string in DB:
                    report_date=metadata_dict.get("date") if isinstance(metadata_dict.get("date"), str) else None
                )
                
                session.add(db_doc)
                await session.flush()
                
                # 3. Create Chunks
                logger.info("Chunking %s...", loaded_doc.filename)
                # Pass raw_pages to the chunker, not a flattened string!
                parent_data, child_data = create_parent_child_chunks(loaded_doc.raw_pages)
                
                # Convert ChunkData to SQLAlchemy Chunk models
                parent_models = []
                for p in parent_data:
                    parent_models.append(Chunk(
                        id=uuid.UUID(p.id),
                        document_id=db_doc.id,
                        is_parent=True,
                        content=p.content,
                        token_count=p.token_count,
                        page_start=p.page_start,
                        page_end=p.page_end,
                        section=p.section,
                        chunk_index=p.chunk_index
                    ))
                    
                child_models = []
                for c in child_data:
                    child_models.append(Chunk(
                        id=uuid.UUID(c.id),
                        document_id=db_doc.id,
                        parent_id=uuid.UUID(c.parent_id) if c.parent_id else None,
                        is_parent=False,
                        content=c.content,
                        token_count=c.token_count,
                        page_start=c.page_start,
                        page_end=c.page_end,
                        section=c.section,
                        chunk_index=c.chunk_index
                    ))
                
                # 4. Embed child chunks
                logger.info("Embedding %d child chunks...", len(child_models))
                texts_to_embed = [c.content for c in child_models]
                
                try:
                    embeddings = await embedder.aembed_documents(texts_to_embed)
                    for chunk_model, emb in zip(child_models, embeddings):
                        chunk_model.embedding = emb
                except Exception as e:
                    logger.error("Embedding generation failed for %s: %s", loaded_doc.filename, str(e))
                    continue 
                
                # 5. Save chunks
                for p_chunk in parent_models:
                    session.add(p_chunk)
                for c_chunk in child_models:
                    session.add(c_chunk)
                    
                await session.commit()
                logger.info("Successfully ingested document: %s", loaded_doc.filename)

        logger.info("Background ingestion completed.")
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
    query = select(Document).order_by(Document.created_at.desc()).offset(skip).limit(limit)
    result = await session.execute(query)
    documents = result.scalars().all()
    
    # Count total
    count_query = select(func.count(Document.id))
    total = await session.execute(count_query)
    
    return {
        "total": total.scalar(),
        "items": [
            {
                "id": str(doc.id),
                "filename": doc.filename,
                "reference": doc.reference,
                "report_date": doc.report_date,
                "client": doc.client,
                "sinister_type": doc.sinister_type,
                "machine": doc.machine,
                "page_count": doc.page_count,
            }
            for doc in documents
        ]
    }
