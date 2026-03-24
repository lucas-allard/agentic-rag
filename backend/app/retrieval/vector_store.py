"""PostgreSQL vector store operations using SQLAlchemy and pgvector."""

import logging
from typing import Sequence

from sqlalchemy import select, func, text
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.chunk import Chunk
from app.models.document import Document

logger = logging.getLogger(__name__)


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
    # Base query for child chunks (they hold the embeddings)
    stmt = select(Chunk, Chunk.embedding.cosine_distance(query_embedding).label("distance"))
    stmt = stmt.where(Chunk.is_parent == False)

    # Optional metadata filters (joined with Document)
    if filters:
        stmt = stmt.join(Document, Chunk.document_id == Document.id)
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

    # Order by cosine distance (closest first)
    stmt = stmt.order_by("distance").limit(top_k)

    # Eager load the related document to avoid async lazy loading errors
    from sqlalchemy.orm import selectinload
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
    # Convert query to tsquery string (simple 'AND' for all words)
    words = [w for w in query.split() if w.isalnum()]
    if not words:
        return []
        
    ts_query = func.plainto_tsquery("french", query)
    rank_col = func.ts_rank(Chunk.search_vector, ts_query).label("rank")
    
    stmt = select(Chunk, rank_col)
    stmt = stmt.where(Chunk.search_vector.op("@@")(ts_query))
    stmt = stmt.where(Chunk.is_parent == False)

    if filters:
        stmt = stmt.join(Document, Chunk.document_id == Document.id)
        if filters.get("reference"):
            stmt = stmt.where(Document.reference == filters["reference"])
        if filters.get("client"):
            stmt = stmt.where(func.lower(Document.client).contains(filters["client"].lower()))
        if filters.get("machine"):
            stmt = stmt.where(func.lower(Document.machine).contains(filters["machine"].lower()))

    # Order by rank (highest first)
    stmt = stmt.order_by(rank_col.desc()).limit(top_k)
    
    # Eager load the related document
    from sqlalchemy.orm import selectinload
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

    stmt = select(Chunk).where(Chunk.id.in_(parent_ids))
    result = await session.execute(stmt)
    parents = result.scalars().all()
    
    return {str(p.id): p for p in parents}
