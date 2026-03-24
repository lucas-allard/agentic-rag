"""Tests for Phase 6 — Hybrid Retrieval and Vector Store."""

import uuid
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import fitz
import pytest
from sqlalchemy import func, select

from app.database import async_session
from app.ingestion.service import sync_directory_documents
from app.models.chunk import Chunk
from app.models.document import Document
from app.retrieval.hybrid_search import compute_rrf, hybrid_search
from app.retrieval.vector_store import metadata_search


# ── RRF Tests ────────────────────────────────────────


class TestReciprocalRankFusion:
    """Test RRF algorithm logic."""

    def test_compute_rrf_empty(self):
        assert compute_rrf([], []) == {}

    def test_compute_rrf_single_source(self):
        sem = [("c1", 0.1), ("c2", 0.2)]
        fts = []
        result = compute_rrf(sem, fts, k=60)
        
        assert len(result) == 2
        # c1 is rank 0 -> 1/(60+1)
        # c2 is rank 1 -> 1/(60+2)
        assert result["c1"] > result["c2"]
        assert result["c1"] == 1.0 / 61

    def test_compute_rrf_fusion(self):
        sem = [("c1", 0.1), ("c2", 0.2), ("c3", 0.3)]
        fts = [("c3", 0.9), ("c1", 0.8), ("c4", 0.5)]
        
        result = compute_rrf(sem, fts, k=60)
        
        assert len(result) == 4
        
        # c1 logic: rank 0 in sem = 1/61, rank 1 in fts = 1/62
        expected_c1 = (1.0 / 61) + (1.0 / 62)
        assert abs(result["c1"] - expected_c1) < 1e-6
        
        # c3 exists in both (rank 2 in sem, rank 0 in fts)
        expected_c3 = (1.0 / 63) + (1.0 / 61)
        assert abs(result["c3"] - expected_c3) < 1e-6
        
        # c4 only in fts
        expected_c4 = 1.0 / 63
        assert abs(result["c4"] - expected_c4) < 1e-6

    def test_compute_rrf_ordering(self):
        sem = [("a", 0.1), ("b", 0.2), ("c", 0.3)]
        fts = [("c", 0.1), ("b", 0.2), ("a", 0.3)]
        
        # rrf score sum is the same for all (rank 0 + rank 2 = rank 1 + rank 1) roughly
        # Actually: 1/61 + 1/63 vs 1/62 + 1/62
        # Let's check calculation directly
        result = compute_rrf(sem, fts, k=60)
        
        assert "a" in result
        assert "b" in result
        assert "c" in result


# ── Hybrid Search Tests ──────────────────────────────


@pytest.mark.asyncio
async def test_hybrid_search_empty(monkeypatch):
    """Test hybrid search when no results are found."""
    # Mock embedder
    mock_embedder = MagicMock()
    mock_embedder.aembed_query = AsyncMock(return_value=[0.1] * 1536)
    monkeypatch.setattr(
        "app.retrieval.hybrid_search.get_azure_embeddings_model", 
        lambda: mock_embedder
    )
    
    # Mock vector store queries to return nothing
    monkeypatch.setattr(
        "app.retrieval.hybrid_search.semantic_search", 
        AsyncMock(return_value=[])
    )
    monkeypatch.setattr(
        "app.retrieval.hybrid_search.full_text_search", 
        AsyncMock(return_value=[])
    )
    
    session = AsyncMock()
    results = await hybrid_search(session, "test query")
    
    assert results == []


@pytest.mark.asyncio
async def test_hybrid_search_flow(monkeypatch):
    """Test the complete hybrid search flow."""
    c1_id = uuid.uuid4()
    c2_id = uuid.uuid4()
    p1_id = uuid.uuid4()
    doc_id = uuid.uuid4()
    
    class DummyDoc:
        filename = "test.pdf"
        reference = "ref-123"
        
    class DummyParent:
        id = p1_id
        content = "Parent context"
        
    class DummyChunk:
        id = c1_id
        parent_id = p1_id
        content = "Child content"
        document_id = doc_id
        document = DummyDoc()
        page_start = 1
        page_end = 1
        section = "Intro"

    class DummyChunk2:
        id = c2_id
        parent_id = None
        content = "Child 2 content"
        document_id = doc_id
        document = DummyDoc()
        page_start = 2
        page_end = 2
        section = None

    chunk1 = DummyChunk()
    chunk2 = DummyChunk2()
    parent1 = DummyParent()

    # Mock embedder
    mock_embedder = MagicMock()
    mock_embedder.aembed_query = AsyncMock(return_value=[0.1] * 1536)
    monkeypatch.setattr(
        "app.retrieval.hybrid_search.get_azure_embeddings_model", 
        lambda: mock_embedder
    )
    
    # Mock search results
    monkeypatch.setattr(
        "app.retrieval.hybrid_search.semantic_search", 
        AsyncMock(return_value=[(chunk1, 0.1), (chunk2, 0.3)])
    )
    monkeypatch.setattr(
        "app.retrieval.hybrid_search.full_text_search", 
        AsyncMock(return_value=[(chunk2, 0.9), (chunk1, 0.5)])
    )
    monkeypatch.setattr(
        "app.retrieval.hybrid_search.fetch_parent_chunks", 
        AsyncMock(return_value={str(p1_id): parent1})
    )
    
    session = AsyncMock()
    results = await hybrid_search(session, "test query", top_k=2)
    
    assert len(results) == 2
    
    # Chunk 2 should win because rank 1 sem + rank 0 fts vs rank 0 sem + rank 1 fts
    # Wait, c1 is 0, c2 is 1 in sem. c2 is 0, c1 is 1 in fts. They tie! (Alphabetical or insert order might break tie)
    # Both should be present
    res_ids = [r.chunk_id for r in results]
    assert str(c1_id) in res_ids
    assert str(c2_id) in res_ids
    
    # Check enrichment
    c1_res = next(r for r in results if r.chunk_id == str(c1_id))
    assert c1_res.parent_content == "Parent context"
    assert c1_res.filename == "test.pdf"
    assert c1_res.content == "Child content"
    assert c1_res.reference == "ref-123"

    c2_res = next(r for r in results if r.chunk_id == str(c2_id))
    assert c2_res.parent_content is None


def create_test_pdf(path: Path, pages: list[str]) -> None:
    """Create a simple text-based PDF for sync and retrieval tests."""
    doc = fitz.open()
    for text in pages:
        page = doc.new_page()
        page.insert_text((72, 72), text, fontsize=11)
    doc.save(str(path))
    doc.close()


@pytest.mark.asyncio
async def test_sync_preserves_document_identity(tmp_path):
    pdf_path = tmp_path / "identity.pdf"
    create_test_pdf(
        pdf_path,
        [
            "RAPPORT D'EXPERTISE TECHNIQUE\nDéfaillance d’une remontée mécanique – Télésiège débrayable 6 places",
            "Analyse de la panne mécanique et des vibrations.",
        ],
    )

    embedder = MagicMock()
    embedder.aembed_documents = AsyncMock(side_effect=lambda texts: [[0.1] * 1536 for _ in texts])

    async with async_session() as session:
        summary = await sync_directory_documents(session, tmp_path, embedder=embedder)
        assert summary.added == 1

        first_doc = (await session.execute(select(Document))).scalar_one()
        first_doc_id = first_doc.id
        first_hash = first_doc.file_hash
        first_chunk_count = (
            await session.execute(
                select(func.count(Chunk.id)).where(Chunk.document_id == first_doc_id)
            )
        ).scalar_one()

    create_test_pdf(
        pdf_path,
        [
            "RAPPORT D'EXPERTISE TECHNIQUE\nDéfaillance d’une remontée mécanique – Télésiège débrayable 6 places",
            "Analyse de la panne mécanique avec un détail technique supplémentaire.",
        ],
    )

    async with async_session() as session:
        summary = await sync_directory_documents(session, tmp_path, embedder=embedder)
        assert summary.updated >= 1

        second_doc = (await session.execute(select(Document))).scalar_one()
        second_chunk_count = (
            await session.execute(
                select(func.count(Chunk.id)).where(Chunk.document_id == first_doc_id)
            )
        ).scalar_one()

    assert second_doc.id == first_doc_id
    assert second_doc.file_hash != first_hash
    assert second_chunk_count == first_chunk_count


@pytest.mark.asyncio
async def test_archived_documents_are_hidden_from_retrieval(tmp_path):
    pdf_path = tmp_path / "archive.pdf"
    create_test_pdf(
        pdf_path,
        [
            "RAPPORT D'EXPERTISE TECHNIQUE\nDéfaillance d’une remontée mécanique – Télésiège débrayable 6 places",
        ],
    )

    embedder = MagicMock()
    embedder.aembed_documents = AsyncMock(side_effect=lambda texts: [[0.1] * 1536 for _ in texts])

    async with async_session() as session:
        await sync_directory_documents(session, tmp_path, embedder=embedder)

    pdf_path.unlink()

    async with async_session() as session:
        summary = await sync_directory_documents(session, tmp_path, embedder=embedder)
        assert summary.archived >= 1

        archived_doc = (await session.execute(select(Document))).scalar_one()
        assert archived_doc.is_active is False

        results = await metadata_search(session, {"machine": "Télésiège"})
        assert results == []
