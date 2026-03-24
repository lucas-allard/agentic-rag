"""Tests for Phase 2 — Foundation components."""

import uuid
from datetime import datetime

import pytest
from pydantic import ValidationError

from app.config import Settings
from app.models import Base
from app.models.document import Document
from app.models.chunk import Chunk
from app.models.conversation import Conversation, Message, MessageRole
from app.models.feedback import Feedback


# ── Config Tests ──────────────────────────────────────


class TestSettings:
    """Verify application configuration loading."""

    def test_default_settings(self):
        """Settings should load with sensible defaults."""
        s = Settings(
            _env_file=None,
            AZURE_OPENAI_ENDPOINT="https://test.openai.azure.com/",
            AZURE_OPENAI_API_KEY="test-key",
        )
        assert s.agent_max_steps == 6
        assert s.chunk_size_child == 300
        assert s.chunk_size_parent == 1500
        assert s.embedding_dimensions == 1536
        assert s.retrieval_top_k == 8
        assert "asyncpg" in s.database_url

    def test_sync_database_url(self):
        """sync_database_url should convert asyncpg to psycopg2."""
        s = Settings(
            _env_file=None,
            DATABASE_URL="postgresql+asyncpg://u:p@host/db",
            AZURE_OPENAI_ENDPOINT="https://test.openai.azure.com/",
            AZURE_OPENAI_API_KEY="test-key",
        )
        assert "psycopg2" in s.sync_database_url
        assert "asyncpg" not in s.sync_database_url

    def test_runtime_database_url_for_tests(self):
        """APP_ENV=test should use the dedicated test database URL."""
        s = Settings(
            _env_file=None,
            APP_ENV="test",
            DATABASE_URL="postgresql+asyncpg://u:p@host/db",
            DATABASE_URL_TEST="postgresql+asyncpg://u:p@host/db_test",
            AZURE_OPENAI_ENDPOINT="https://test.openai.azure.com/",
            AZURE_OPENAI_API_KEY="test-key",
        )
        assert s.runtime_database_url.endswith("/db_test")
        assert "psycopg2" in s.sync_database_url

    def test_custom_settings(self):
        """Settings should accept custom values."""
        s = Settings(
            _env_file=None,
            AGENT_MAX_STEPS=10,
            CHUNK_SIZE_CHILD=500,
            RETRIEVAL_TOP_K=15,
            AZURE_OPENAI_ENDPOINT="https://test.openai.azure.com/",
            AZURE_OPENAI_API_KEY="test-key",
        )
        assert s.agent_max_steps == 10
        assert s.chunk_size_child == 500
        assert s.retrieval_top_k == 15


# ── Model Tests ──────────────────────────────────────


class TestDocumentModel:
    """Verify Document model structure."""

    def test_create_document(self):
        """Document should be instantiable with required fields."""
        doc = Document(
            filename="rapport_2024_0142.pdf",
            filepath="/data/rapports/rapport_2024_0142.pdf",
            file_hash="abc123def456",
            page_count=15,
            is_scanned=False,
            reference="2024-0142",
            client="Assurance XYZ",
            sinister_type="Panne mécanique",
            machine="Compresseur Bitzer",
            expert="Jean Dupont",
        )
        assert doc.filename == "rapport_2024_0142.pdf"
        assert doc.reference == "2024-0142"
        assert doc.is_scanned is False
        assert doc.extra_metadata is None  # Default applies only on INSERT

    def test_document_extra_metadata(self):
        """Document should support extensible metadata via JSONB."""
        doc = Document(
            filename="test.pdf",
            filepath="/test.pdf",
            file_hash="hash123",
            extra_metadata={"custom_field": "custom_value", "priority": "high"},
        )
        assert doc.extra_metadata["custom_field"] == "custom_value"

    def test_document_table_name(self):
        assert Document.__tablename__ == "documents"


class TestChunkModel:
    """Verify Chunk model structure and parent-child hierarchy."""

    def test_create_parent_chunk(self):
        """Parent chunks should be flagged correctly."""
        parent = Chunk(
            document_id=uuid.uuid4(),
            is_parent=True,
            content="This is a large parent chunk with lots of context...",
            token_count=1500,
            page_start=1,
            page_end=3,
            section="Introduction",
            chunk_index=0,
        )
        assert parent.is_parent is True
        assert parent.token_count == 1500
        assert parent.embedding is None  # Parents don't have embeddings

    def test_create_child_chunk(self):
        """Child chunks should reference a parent."""
        parent_id = uuid.uuid4()
        child = Chunk(
            document_id=uuid.uuid4(),
            parent_id=parent_id,
            is_parent=False,
            content="Small precise chunk for retrieval.",
            token_count=300,
            page_start=1,
            page_end=1,
            chunk_index=0,
        )
        assert child.is_parent is False
        assert child.parent_id == parent_id
        assert child.token_count == 300

    def test_chunk_table_name(self):
        assert Chunk.__tablename__ == "chunks"


class TestConversationModel:
    """Verify Conversation and Message models."""

    def test_create_conversation(self):
        conv = Conversation(title="Test conversation")
        assert conv.title == "Test conversation"

    def test_create_message(self):
        msg = Message(
            conversation_id=uuid.uuid4(),
            role=MessageRole.USER,
            content="Quels sont les sinistres en 2023 ?",
        )
        assert msg.role == "user"
        assert "sinistres" in msg.content

    def test_message_roles(self):
        """All expected roles should be valid."""
        assert MessageRole.USER == "user"
        assert MessageRole.ASSISTANT == "assistant"
        assert MessageRole.SYSTEM == "system"
        assert MessageRole.TOOL == "tool"

    def test_conversation_table_name(self):
        assert Conversation.__tablename__ == "conversations"
        assert Message.__tablename__ == "messages"


class TestFeedbackModel:
    """Verify Feedback model."""

    def test_create_positive_feedback(self):
        fb = Feedback(message_id=uuid.uuid4(), rating=1, comment="Très utile !")
        assert fb.rating == 1
        assert "👍" in repr(fb)

    def test_create_negative_feedback(self):
        fb = Feedback(message_id=uuid.uuid4(), rating=-1)
        assert fb.rating == -1
        assert "👎" in repr(fb)


# ── ORM Metadata Tests ──────────────────────────────


class TestORMMetadata:
    """Verify all models are registered in Base.metadata."""

    def test_all_tables_registered(self):
        """All expected tables should be in the metadata."""
        table_names = set(Base.metadata.tables.keys())
        expected = {"documents", "chunks", "conversations", "messages", "feedback"}
        assert expected.issubset(table_names), f"Missing tables: {expected - table_names}"

    def test_document_indexes(self):
        """Document table should have indexes on metadata columns."""
        doc_table = Base.metadata.tables["documents"]
        index_names = {idx.name for idx in doc_table.indexes}
        assert "ix_documents_reference" in index_names
        assert "ix_documents_client" in index_names
        assert "ix_documents_sinister_type" in index_names

    def test_chunk_indexes(self):
        """Chunk table should have HNSW and GIN indexes."""
        chunk_table = Base.metadata.tables["chunks"]
        index_names = {idx.name for idx in chunk_table.indexes}
        assert "ix_chunks_embedding" in index_names
        assert "ix_chunks_search_vector" in index_names
