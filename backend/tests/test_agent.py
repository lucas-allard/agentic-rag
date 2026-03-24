"""Tests for Phase 4 — Agent components (state, tools, guardrails, graph)."""

import uuid

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from app.agent.state import AgentState, Citation, RetrievedDocument
from app.agent.tools import (
    ALL_TOOLS,
    ask_user_clarification,
    compare_documents,
    filter_by_metadata,
    get_document_summary,
    parse_retrieval_tool_output,
    search_documents,
)
from app.agent.guardrails import (
    MAX_STEPS_RESPONSE,
    OFF_TOPIC_RESPONSE,
    SERVICE_UNAVAILABLE_RESPONSE,
    build_fallback_response,
    check_step_limit,
    is_off_topic,
)
from app.agent.prompts import GRADING_PROMPT, REWRITE_PROMPT, SYSTEM_PROMPT


# ── State Tests ──────────────────────────────────────


class TestAgentState:
    """Verify agent state structure and data classes."""

    def test_retrieved_document(self):
        doc = RetrievedDocument(
            chunk_id="c1",
            parent_chunk_id="p1",
            content="Some content",
            document_id="d1",
            filename="report.pdf",
            reference="2024-0142",
            score=0.95,
        )
        assert doc.chunk_id == "c1"
        assert doc.score == 0.95
        assert doc.reference == "2024-0142"

    def test_citation(self):
        cite = Citation(
            document_id="d1",
            filename="report.pdf",
            reference="2024-0142",
            page_start=5,
            page_end=7,
            section="Conclusion",
            excerpt="La cause racine est...",
        )
        d = cite.to_dict()
        assert d["reference"] == "2024-0142"
        assert d["page_start"] == 5
        assert d["excerpt"] == "La cause racine est..."

    def test_agent_state_type(self):
        """AgentState should be a TypedDict with expected keys."""
        keys = AgentState.__annotations__.keys()
        assert "messages" in keys
        assert "documents" in keys
        assert "citations" in keys
        assert "step_count" in keys
        assert "conversation_id" in keys
        assert "final_response" in keys


# ── Tools Tests ──────────────────────────────────────


class TestTools:
    """Verify tool definitions and invocability."""

    def test_all_tools_list(self):
        """ALL_TOOLS should expose only reliable V1 tools."""
        assert len(ALL_TOOLS) == 2

    def test_tool_names(self):
        """Each tool should have a unique name."""
        names = {t.name for t in ALL_TOOLS}
        expected = {
            "search_documents",
            "filter_by_metadata",
        }
        assert names == expected

    @pytest.mark.asyncio
    async def test_search_documents_invocable(self, monkeypatch):
        """search_documents should be callable."""
        from unittest.mock import AsyncMock, MagicMock
        monkeypatch.setattr("app.agent.tools.hybrid_search", AsyncMock(return_value=[]))
        mock_cm = MagicMock()
        mock_cm.__aenter__ = AsyncMock()
        mock_cm.__aexit__ = AsyncMock()
        monkeypatch.setattr("app.agent.tools.async_session", lambda: mock_cm)
        result = await search_documents.ainvoke({"query": "test query", "top_k": 5})
        assert isinstance(result, str)
        payload = parse_retrieval_tool_output(result)
        assert payload is not None
        assert payload["results"] == []
        assert "Aucun document" in payload["summary"]

    @pytest.mark.asyncio
    async def test_filter_by_metadata_invocable(self, monkeypatch):
        """filter_by_metadata should accept keyword args."""
        from unittest.mock import AsyncMock, MagicMock
        monkeypatch.setattr("app.agent.tools.metadata_first_search", AsyncMock(return_value=[]))
        mock_cm = MagicMock()
        mock_cm.__aenter__ = AsyncMock()
        mock_cm.__aexit__ = AsyncMock()
        monkeypatch.setattr("app.agent.tools.async_session", lambda: mock_cm)
        result = await filter_by_metadata.ainvoke({
            "reference": "2024-0142",
            "machine": "compresseur",
        })
        assert isinstance(result, str)
        payload = parse_retrieval_tool_output(result)
        assert payload is not None
        assert payload["results"] == []
        assert "Aucun document" in payload["summary"]

    def test_parse_retrieval_tool_output_invalid(self):
        assert parse_retrieval_tool_output("not-json") is None

    def test_get_document_summary_invocable(self):
        result = get_document_summary.invoke({"document_reference": "REF-001"})
        assert isinstance(result, str)

    def test_compare_documents_invocable(self):
        result = compare_documents.invoke({"references": ["REF-001", "REF-002"]})
        assert isinstance(result, str)

    def test_ask_clarification_invocable(self):
        result = ask_user_clarification.invoke({"question": "De quel dossier parlez-vous ?"})
        assert "CLARIFICATION_NEEDED" in result

    def test_tools_have_descriptions(self):
        """Each tool should have a non-empty description."""
        for tool in ALL_TOOLS:
            assert tool.description, f"Tool {tool.name} has no description"
            assert len(tool.description) > 20


# ── Guardrails Tests ─────────────────────────────────


class TestGuardrails:
    """Verify guardrail functions."""

    def test_off_topic_detection(self):
        """Off-topic questions should be detected."""
        assert is_off_topic("Quelle est la météo à Paris ?") is True
        assert is_off_topic("Quelle cuisine est la meilleure ?") is True
        assert is_off_topic("Quel est le résultat du football ?") is True

    def test_on_topic_not_blocked(self):
        """On-topic questions should pass through."""
        assert is_off_topic("Quels sont les sinistres en 2023 ?") is False
        assert is_off_topic("Résume le dossier 2024-0142") is False
        assert is_off_topic("Cause de la panne du compresseur Bitzer") is False

    def test_step_limit_under(self):
        """Under the limit should return False."""
        assert check_step_limit(0) is False
        assert check_step_limit(3) is False
        assert check_step_limit(5) is False

    def test_step_limit_at_max(self):
        """At or above the limit should return True."""
        assert check_step_limit(6) is True
        assert check_step_limit(10) is True

    def test_fallback_responses(self):
        """Fallback responses should be non-empty French strings."""
        assert len(MAX_STEPS_RESPONSE) > 20
        assert len(OFF_TOPIC_RESPONSE) > 20
        assert len(SERVICE_UNAVAILABLE_RESPONSE) > 20
        assert "Zuhiatz" in OFF_TOPIC_RESPONSE

    def test_fallback_unknown_reason(self):
        """Unknown reason should return generic message."""
        msg = build_fallback_response("unknown_reason")
        assert "erreur" in msg.lower()


# ── Prompts Tests ────────────────────────────────────


class TestPrompts:
    """Verify prompt templates."""

    def test_system_prompt_content(self):
        """System prompt should contain key instructions."""
        assert "Zuhiatz" in SYSTEM_PROMPT
        assert "TOUJOURS" in SYSTEM_PROMPT
        assert "search_documents" in SYSTEM_PROMPT
        assert "filter_by_metadata" in SYSTEM_PROMPT
        assert "Sources" in SYSTEM_PROMPT

    def test_grading_prompt_template(self):
        """Grading prompt should have placeholders."""
        assert "{question}" in GRADING_PROMPT
        assert "{document}" in GRADING_PROMPT
        rendered = GRADING_PROMPT.format(
            question="test?", document="content"
        )
        assert "test?" in rendered

    def test_rewrite_prompt_template(self):
        """Rewrite prompt should have question placeholder."""
        assert "{question}" in REWRITE_PROMPT
        rendered = REWRITE_PROMPT.format(question="pannes 2023")
        assert "pannes 2023" in rendered
