"""Chunk model — parent/child chunks for the parent-child chunking strategy."""

import uuid

from pgvector.sqlalchemy import Vector
from sqlalchemy import ForeignKey, Index, String, Text
from sqlalchemy.dialects.postgresql import TSVECTOR, UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.config import settings
from app.models import Base, TimestampMixin, UUIDPrimaryKeyMixin


class Chunk(Base, UUIDPrimaryKeyMixin, TimestampMixin):
    """A text chunk extracted from a document.

    Uses parent-child chunking strategy:
    - **Child chunks** (~300 tokens): small, indexed in pgvector for precise retrieval.
    - **Parent chunks** (~1500 tokens): larger context sent to the LLM.
    - Children reference their parent via ``parent_id``.
    """

    __tablename__ = "chunks"

    # -- Relationship to document --
    document_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("documents.id", ondelete="CASCADE"), nullable=False
    )
    document: Mapped["Document"] = relationship(back_populates="chunks")  # noqa: F821

    # -- Chunk hierarchy --
    parent_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True), ForeignKey("chunks.id", ondelete="CASCADE")
    )
    is_parent: Mapped[bool] = mapped_column(nullable=False, default=False)

    # -- Content --
    content: Mapped[str] = mapped_column(Text, nullable=False)
    token_count: Mapped[int] = mapped_column(nullable=False, default=0)

    # -- Location in source document --
    page_start: Mapped[int | None] = mapped_column()
    page_end: Mapped[int | None] = mapped_column()
    section: Mapped[str | None] = mapped_column(String(500))
    chunk_index: Mapped[int] = mapped_column(nullable=False, default=0)

    # -- Vector embedding (child chunks only) --
    embedding: Mapped[list[float] | None] = mapped_column(
        Vector(settings.embedding_dimensions)
    )

    # -- Full-text search (child chunks only) --
    search_vector: Mapped[str | None] = mapped_column(TSVECTOR)

    # -- Relationships --
    children: Mapped[list["Chunk"]] = relationship(
        back_populates="parent",
        foreign_keys=[parent_id],
        cascade="all, delete-orphan",
    )
    parent: Mapped["Chunk | None"] = relationship(
        back_populates="children",
        foreign_keys=[parent_id],
        remote_side="Chunk.id",
    )

    __table_args__ = (
        Index("ix_chunks_document_id", "document_id"),
        Index("ix_chunks_parent_id", "parent_id"),
        Index(
            "ix_chunks_embedding",
            "embedding",
            postgresql_using="hnsw",
            postgresql_with={"m": 16, "ef_construction": 64},
            postgresql_ops={"embedding": "vector_cosine_ops"},
        ),
        Index(
            "ix_chunks_search_vector",
            "search_vector",
            postgresql_using="gin",
        ),
    )

    def __repr__(self) -> str:
        kind = "parent" if self.is_parent else "child"
        return f"<Chunk {kind} idx={self.chunk_index} tokens={self.token_count}>"
