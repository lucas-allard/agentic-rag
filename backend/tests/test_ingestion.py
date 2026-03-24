"""Tests for Phase 3 — Ingestion pipeline components."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import fitz  # PyMuPDF
import pytest

from app.ingestion.loader import (
    LoadedDocument,
    compute_file_hash,
    is_scanned_pdf,
    load_pdf,
    load_directory,
)
from app.ingestion.chunker import (
    ChunkData,
    estimate_tokens,
    split_text_by_size,
    create_parent_child_chunks,
)
from app.ingestion.metadata import (
    DocumentMetadata,
    extract_all_metadata,
    extract_deterministic_metadata,
    extract_metadata_from_text,
    parse_llm_metadata_response,
    build_extraction_prompt,
    parse_report_date,
)
from app.ingestion.embedder import batch_texts


# ── Helpers ──────────────────────────────────────────


def create_test_pdf(path: Path, pages: list[str]) -> None:
    """Create a simple text-based PDF for testing."""
    doc = fitz.open()
    for text in pages:
        page = doc.new_page()
        page.insert_text((72, 72), text, fontsize=11)
    doc.save(str(path))
    doc.close()


# ── Loader Tests ─────────────────────────────────────


class TestLoader:
    """Test PDF loading and scanned detection."""

    def test_compute_file_hash(self, tmp_path):
        """File hash should be deterministic."""
        f = tmp_path / "test.txt"
        f.write_text("hello world")
        h1 = compute_file_hash(f)
        h2 = compute_file_hash(f)
        assert h1 == h2
        assert len(h1) == 64  # SHA-256

    def test_load_pdf_text_based(self, tmp_path):
        """Should load a text-based PDF correctly."""
        pdf_path = tmp_path / "report.pdf"
        create_test_pdf(pdf_path, [
            "RAPPORT D'EXPERTISE\nRéférence: 2024-0142\nDate: 15/03/2024",
            "Le compresseur Bitzer a subi une panne mécanique.",
        ])

        doc = load_pdf(pdf_path)
        assert isinstance(doc, LoadedDocument)
        assert doc.page_count == 2
        assert doc.is_scanned is False
        assert doc.filename == "report.pdf"
        assert len(doc.raw_pages) == 2
        assert doc.raw_pages[0]["page_num"] == 1
        assert "RAPPORT" in doc.raw_pages[0]["text"]

    def test_load_pdf_not_found(self):
        """Should raise FileNotFoundError for missing files."""
        with pytest.raises(FileNotFoundError):
            load_pdf("/nonexistent/file.pdf")

    def test_load_pdf_not_pdf(self, tmp_path):
        """Should raise ValueError for non-PDF files."""
        txt = tmp_path / "test.txt"
        txt.write_text("not a pdf")
        with pytest.raises(ValueError, match="Not a PDF"):
            load_pdf(txt)

    def test_load_directory(self, tmp_path):
        """Should load all PDFs from a directory."""
        create_test_pdf(tmp_path / "a.pdf", ["Page A"])
        create_test_pdf(tmp_path / "b.pdf", ["Page B1", "Page B2"])
        (tmp_path / "ignore.txt").write_text("not a pdf")

        docs = load_directory(tmp_path)
        assert len(docs) == 2
        filenames = {d.filename for d in docs}
        assert filenames == {"a.pdf", "b.pdf"}

    def test_load_directory_not_found(self):
        """Should raise for nonexistent directory."""
        with pytest.raises(NotADirectoryError):
            load_directory("/nonexistent/dir")

    def test_scanned_detection_text_pdf(self, tmp_path):
        """Text-based PDF should not be detected as scanned."""
        pdf_path = tmp_path / "text.pdf"
        create_test_pdf(pdf_path, [
            "This is a text-based page with enough content to pass the threshold. " * 5,
        ])
        doc = fitz.open(str(pdf_path))
        assert is_scanned_pdf(doc) is False
        doc.close()


# ── Chunker Tests ────────────────────────────────────


class TestChunker:
    """Test parent-child chunking strategy."""

    def test_estimate_tokens(self):
        """Token estimation should be roughly 4 chars per token."""
        assert estimate_tokens("a" * 400) == 100
        assert estimate_tokens("") == 1  # min 1

    def test_split_text_by_size(self):
        """Should split text into chunks."""
        text = ". ".join([f"Sentence {i}" for i in range(50)])
        chunks = split_text_by_size(text, max_tokens=50)
        assert len(chunks) > 1
        for chunk in chunks:
            assert len(chunk) > 0

    def test_split_preserves_all_content(self):
        """Splitting should not lose content (without overlap)."""
        sentences = [f"Sentence number {i} is here." for i in range(20)]
        text = " ".join(sentences)
        chunks = split_text_by_size(text, max_tokens=30, overlap_tokens=0)
        reassembled = " ".join(chunks)
        # All original sentences should be present
        for s in sentences:
            assert s in reassembled

    def test_split_empty_text(self):
        """Empty text should return empty list."""
        assert split_text_by_size("", max_tokens=100) == []
        assert split_text_by_size("   ", max_tokens=100) == []

    def test_create_parent_child_chunks(self):
        """Should create parent and child chunks with correct relationships."""
        pages = [
            {"page_num": 1, "text": "Introduction. " + "Contenu détaillé. " * 100},
            {"page_num": 2, "text": "Suite du rapport. " * 100},
        ]

        parents, children = create_parent_child_chunks(
            pages, parent_size=200, child_size=50, overlap=10
        )

        assert len(parents) > 0
        assert len(children) > 0

        # All parents should be flagged as parent
        for p in parents:
            assert p.is_parent is True
            assert p.parent_id is None

        # All children should reference a parent
        parent_ids = {p.id for p in parents}
        for c in children:
            assert c.is_parent is False
            assert c.parent_id in parent_ids

        # Children should be smaller than parents
        avg_parent_tokens = sum(p.token_count for p in parents) / len(parents)
        avg_child_tokens = sum(c.token_count for c in children) / len(children)
        assert avg_child_tokens < avg_parent_tokens

    def test_chunk_data_has_uuid(self):
        """Each chunk should have a unique UUID."""
        c1 = ChunkData(content="test1")
        c2 = ChunkData(content="test2")
        assert c1.id != c2.id
        assert len(c1.id) == 36  # UUID format


# ── Metadata Tests ───────────────────────────────────


class TestMetadata:
    """Test metadata extraction."""

    def test_regex_reference_extraction(self):
        """Should extract reference number via regex."""
        text = "Rapport d'expertise\nRéférence: 2024-0142\nDate: 15/03/2024"
        meta = extract_metadata_from_text(text)
        assert meta.reference == "2024-0142"

    def test_regex_date_extraction(self):
        """Should extract date via regex."""
        text = "Rapport du 15/03/2024\nExpert: Jean Dupont"
        meta = extract_metadata_from_text(text)
        assert meta.report_date == "15/03/2024"

    def test_regex_no_match(self):
        """Should return empty metadata when no patterns match."""
        text = "Nothing relevant here"
        meta = extract_metadata_from_text(text)
        assert meta.reference is None
        assert meta.report_date is None

    def test_parse_llm_response_valid(self):
        """Should parse valid JSON from LLM."""
        response = '''Voici les métadonnées :
        {
            "reference": "2024-0142",
            "report_date": "2024-03-15",
            "client": "Assurance XYZ",
            "sinister_type": "Panne mécanique",
            "machine": "Compresseur Bitzer",
            "expert": "Jean Dupont"
        }'''
        meta = parse_llm_metadata_response(response)
        assert meta.reference == "2024-0142"
        assert meta.client == "Assurance XYZ"
        assert meta.machine == "Compresseur Bitzer"

    def test_parse_llm_response_invalid(self):
        """Should return empty metadata for invalid JSON."""
        meta = parse_llm_metadata_response("not json at all")
        assert meta.reference is None

    def test_parse_llm_response_partial(self):
        """Should handle partial JSON (some fields null)."""
        response = '{"reference": "REF-001", "client": null, "report_date": null, "sinister_type": null, "machine": null, "expert": null}'
        meta = parse_llm_metadata_response(response)
        assert meta.reference == "REF-001"
        assert meta.client is None

    def test_build_extraction_prompt(self):
        """Prompt should contain the input text."""
        prompt = build_extraction_prompt("Mon rapport d'expertise")
        assert "Mon rapport" in prompt
        assert "JSON" in prompt

    def test_metadata_to_dict(self):
        """to_dict should include all fields."""
        meta = DocumentMetadata(reference="REF-001", client="Test")
        d = meta.to_dict()
        assert d["reference"] == "REF-001"
        assert d["client"] == "Test"
        assert "sinister_type" in d

    def test_parse_report_date(self):
        parsed, raw = parse_report_date("15/03/2024")
        assert parsed.isoformat() == "2024-03-15"
        assert raw is None

        parsed, raw = parse_report_date("15 mars 2024")
        assert parsed.isoformat() == "2024-03-15"
        assert raw is None

        parsed, raw = parse_report_date("not a date")
        assert parsed is None
        assert raw == "not a date"

    def test_deterministic_metadata_real_pdf(self):
        pdf_path = Path("data/documents/rapport_expertise_remontee_mecanique_complet.pdf")
        doc = load_pdf(pdf_path)
        first_pages_text = "\n".join(page["text"] for page in doc.raw_pages[:2])
        meta = extract_deterministic_metadata(first_pages_text, doc.filename)

        assert meta.machine == "Télésiège débrayable 6 places"
        assert meta.sinister_type == "panne mécanique"
        assert meta.reference is None
        assert meta.report_date is None
        assert meta.client is None
        assert meta.expert is None

    @pytest.mark.asyncio
    async def test_extract_all_metadata_prefers_deterministic_values(self, monkeypatch):
        from app import config as app_config

        monkeypatch.setattr(app_config.settings, "app_env", "development")

        fake_llm = SimpleNamespace(
            ainvoke=AsyncMock(
                return_value=SimpleNamespace(
                    content='{"reference":"LLM-001","report_date":"2024-01-01","client":"Client LLM","sinister_type":"incendie","machine":"Mauvaise machine","expert":"Expert LLM"}'
                )
            )
        )
        monkeypatch.setattr("app.ingestion.metadata.get_azure_chat_model", lambda model_type="grading": fake_llm)

        text = (
            "RAPPORT D'EXPERTISE TECHNIQUE\n"
            "Défaillance d’une remontée mécanique – Télésiège débrayable 6 places\n"
            "Le rapport décrit une panne mécanique majeure."
        )
        result = await extract_all_metadata(text, "rapport.pdf")

        assert result["machine"] == "Télésiège débrayable 6 places"
        assert result["sinister_type"] == "panne mécanique"
        assert result["reference"] == "LLM-001"
        assert result["client"] == "Client LLM"
        assert result["expert"] == "Expert LLM"


# ── Embedder Tests ───────────────────────────────────


class TestEmbedder:
    """Test embedding utilities."""

    def test_batch_texts(self):
        """Should split texts into batches."""
        texts = [f"text_{i}" for i in range(35)]
        batches = batch_texts(texts, batch_size=16)
        assert len(batches) == 3  # 16 + 16 + 3
        assert len(batches[0]) == 16
        assert len(batches[2]) == 3

    def test_batch_empty(self):
        """Empty input should return empty list."""
        assert batch_texts([]) == []
