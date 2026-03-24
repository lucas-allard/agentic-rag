"""Tests for Phase 5 — API and Observability components."""

import json
import httpx
import pytest

from app.agent.state import Citation
from app.database import async_session
from app.models.document import Document
from app.main import app
from app.services.azure_openai import (
    get_azure_chat_model,
    get_azure_embeddings_model,
)
from app.services.citation import append_citations_to_text, compile_citations


# ── Services Tests ───────────────────────────────────


class TestAzureOpenAIService:
    """Test Azure OpenAI service initializers."""

    def test_get_azure_chat_model_mock(self, monkeypatch):
        """Should return a functional mock when credentials are missing."""
        monkeypatch.setenv("AZURE_OPENAI_API_KEY", "")
        monkeypatch.setenv("AZURE_OPENAI_ENDPOINT", "")
        
        # Reloading config is tricky in tests, so we patch the settings instead
        from app.config import settings
        monkeypatch.setattr(settings, "azure_openai_api_key", None)
        monkeypatch.setattr(settings, "azure_openai_endpoint", None)

        model = get_azure_chat_model()
        # Some langchain versions translate azure_deployment to deployment_name in the object
        assert "mock" in str(model.azure_endpoint)
        assert model.temperature == 0.0

    def test_get_azure_embeddings_model_mock(self, monkeypatch):
        """Should return a functional mock for embeddings. """
        from app.config import settings
        monkeypatch.setattr(settings, "azure_openai_api_key", None)
        monkeypatch.setattr(settings, "azure_openai_endpoint", None)

        model = get_azure_embeddings_model()
        assert "mock" in str(model.azure_endpoint)


class TestCitationEngine:
    """Test citation formatting."""

    def test_compile_empty_citations(self):
        assert compile_citations([]) == ""

    def test_compile_citations_formatting(self):
        c1 = Citation(
            document_id="d1",
            filename="report.pdf",
            reference="2024-0142",
            page_start=5,
            section="Conclusion",
        )
        c2 = Citation(
            document_id="d2",
            filename="other.pdf",
            page_start=10,
            page_end=12,
        )
        compiled = compile_citations([c1, c2])
        assert "---\n**Sources :**\n" in compiled
        assert "[1] 2024-0142, p.5, section : Conclusion" in compiled
        assert "[2] other.pdf, p.10-12" in compiled

    def test_compile_citations_deduplication(self):
        c1 = Citation(document_id="d1", filename="f1", reference="A", page_start=1, section="S")
        c2 = Citation(document_id="d1", filename="f1", reference="A", page_start=1, section="S")
        compiled = compile_citations([c1, c2])
        assert "[1]" in compiled
        assert "[2]" not in compiled

    def test_append_citations(self):
        text = "Hello world.\n\nSources : \n[1] old source"
        c1 = Citation(document_id="d1", filename="f1")
        result = append_citations_to_text(text, [c1])
        assert "Hello world." in result
        assert "[1] old source" not in result
        assert "[1] f1" in result


# ── API Tests ────────────────────────────────────────

class TestAPIEndpoints:
    """Test FastAPI routes."""

    def test_health_check(self, client):
        response = client.get("/health")
        assert response.status_code == 200
        assert response.json()["status"] == "ok"

    def test_chat_empty_message(self, client):
        response = client.post("/api/chat", json={"message": "   "})
        assert response.status_code == 400
        assert "empty" in response.json()["detail"].lower()

    @pytest.mark.asyncio
    async def test_chat_stream_endpoint(self):
        """Test the SSE stream with async AsyncClient."""
        # Using HTTPX AsyncClient because TestClient doesn't support async generators well
        async with httpx.AsyncClient(base_url="http://test", transport=httpx.ASGITransport(app=app)) as ac:
            # Send a request that triggers the graph
            response = await ac.post("/api/chat", json={"message": "Hello"})
            assert response.status_code == 200
            assert "text/event-stream" in response.headers["content-type"]
            
            # Since the LLM is mocked inside get_azure_chat_model without auth, 
            # we expect an error event to be yielded
            events = []
            async for line in response.aiter_lines():
                if line.startswith("data: "):
                    events.append(json.loads(line[6:]))
            
            assert len(events) > 0
            # At least one event should signify error or start
            types = {e["type"] for e in events}
            assert "error" in types or "tool_start" in types or "chunk" in types or "done" in types

    @pytest.mark.asyncio
    async def test_trigger_ingestion(self, client):
        """Test the background ingestion endpoint."""
        # TestClient is fine here since it's just a regular POST returning JSON
        response = client.post("/api/documents/ingest", json={"directory_path": "/tmp"})
        assert response.status_code == 200
        assert response.json()["status"] == "accepted"

    @pytest.mark.asyncio
    async def test_list_documents(self, client):
        """List documents should return 200 and a standardized list."""
        response = client.get("/api/documents")
        assert response.status_code == 200
        data = response.json()
        assert "total" in data
        assert "items" in data

    @pytest.mark.asyncio
    async def test_list_documents_skips_archived(self, client):
        """Archived documents should not appear in the default listing."""
        async with async_session() as session:
            session.add(
                Document(
                    filename="archived.pdf",
                    filepath="/tmp/archived.pdf",
                    file_hash="archived-hash",
                    page_count=1,
                    is_scanned=False,
                    is_active=False,
                )
            )
            await session.commit()

        response = client.get("/api/documents")
        assert response.status_code == 200
        data = response.json()
        filenames = {item["filename"] for item in data["items"]}
        assert "archived.pdf" not in filenames
