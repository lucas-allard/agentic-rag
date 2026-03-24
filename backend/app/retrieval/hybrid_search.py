"""Hybrid search engine using Reciprocal Rank Fusion (RRF)."""

import logging

from sqlalchemy.ext.asyncio import AsyncSession

from app.agent.state import RetrievedDocument
from app.retrieval.vector_store import (
    fetch_parent_chunks,
    full_text_search,
    metadata_search,
    semantic_search,
)
from app.services.citation import normalize_excerpt
from app.services.azure_openai import get_azure_embeddings_model

logger = logging.getLogger(__name__)


def compute_rrf(
    semantic_results: list[tuple[str, float]],
    fts_results: list[tuple[str, float]],
    k: int = 60,
) -> dict[str, float]:
    """Compute Reciprocal Rank Fusion (RRF) scores.

    Args:
        semantic_results: List of (chunk_id, score) ordered by rank.
        fts_results: List of (chunk_id, score) ordered by rank.
        k: RRF constant (typically 60).

    Returns:
        Dict mapping chunk_id to RRF score (higher is better).
    """
    rrf_scores: dict[str, float] = {}

    # Rank 1 is at index 0
    for rank, (chunk_id, _) in enumerate(semantic_results):
        if chunk_id not in rrf_scores:
            rrf_scores[chunk_id] = 0.0
        rrf_scores[chunk_id] += 1.0 / (k + rank + 1)

    for rank, (chunk_id, _) in enumerate(fts_results):
        if chunk_id not in rrf_scores:
            rrf_scores[chunk_id] = 0.0
        rrf_scores[chunk_id] += 1.0 / (k + rank + 1)

    return rrf_scores


async def hybrid_search(
    session: AsyncSession,
    query: str,
    top_k: int = 8,
    filters: dict | None = None,
) -> list[RetrievedDocument]:
    """Perform hybrid search (semantic + full-text) with RRF fusion.

    Retrieves child chunks using both methods, merges them with RRF,
    then expands to parent chunks for LLM context.

    Args:
        session: DB session.
        query: User search query.
        top_k: Final number of documents to return.
        filters: Optional metadata filters.

    Returns:
        List of RetrievedDocument objects, enriched with parent content and metadata.
    """
    embedder = get_azure_embeddings_model()
    try:
        query_embedding = await embedder.aembed_query(query)
    except Exception as exc:
        logger.error("Failed to generate embedding: %s", exc)
        query_embedding = None

    semantic_res = []
    if query_embedding:
        semantic_res = await semantic_search(session, query_embedding, top_k * 2, filters)
    fts_res = await full_text_search(session, query, top_k * 2, filters)

    sem_list = [(str(chunk.id), dist) for chunk, dist in semantic_res]
    fts_list = [(str(chunk.id), rank) for chunk, rank in fts_res]
    rrf_dict = compute_rrf(sem_list, fts_list)
    if not rrf_dict:
        return []

    sorted_chunk_ids = sorted(rrf_dict.items(), key=lambda x: x[1], reverse=True)[:top_k]
    chunk_map = {str(c.id): c for c, _ in semantic_res + fts_res}
    top_chunks_with_scores = [
        (chunk_map[cid], score) for cid, score in sorted_chunk_ids if cid in chunk_map
    ]
    top_chunks = [chunk for chunk, _ in top_chunks_with_scores]
    parents_map = await fetch_parent_chunks(session, top_chunks)
    retrieved_docs: list[RetrievedDocument] = []

    for chunk, rrf_score in top_chunks_with_scores:
        parent = parents_map.get(str(chunk.parent_id))
        doc = chunk.document
        llm_content = parent.content if parent else chunk.content
        retrieved = RetrievedDocument(
            chunk_id=str(chunk.id),
            parent_chunk_id=str(parent.id) if parent else None,
            content=chunk.content,
            parent_content=parent.content if parent else None,
            document_id=str(chunk.document_id),
            filename=doc.filename if doc else "Unknown",
            reference=doc.reference if doc else None,
            page_start=chunk.page_start,
            page_end=chunk.page_end,
            section=chunk.section,
            score=rrf_score,
            excerpt=normalize_excerpt(llm_content),
            open_url=f"/api/documents/{chunk.document_id}/file",
        )
        retrieved_docs.append(retrieved)

    logger.info("Hybrid search returned %d results for query %r", len(retrieved_docs), query)
    return retrieved_docs


async def metadata_first_search(
    session: AsyncSession,
    filters: dict,
    top_k: int = 10,
) -> list[RetrievedDocument]:
    """Perform a metadata-first retrieval for structured filters only."""
    results = await metadata_search(session, filters=filters, top_k=top_k)
    logger.info("Metadata-first search returned %d results", len(results))
    return results
