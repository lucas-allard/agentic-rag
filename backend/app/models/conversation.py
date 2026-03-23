"""Conversation and Message models for chat history persistence."""

import uuid
from enum import StrEnum

from sqlalchemy import ForeignKey, String, Text
from sqlalchemy.dialects.postgresql import JSONB, UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.models import Base, TimestampMixin, UUIDPrimaryKeyMixin


class MessageRole(StrEnum):
    USER = "user"
    ASSISTANT = "assistant"
    SYSTEM = "system"
    TOOL = "tool"


class Conversation(Base, UUIDPrimaryKeyMixin, TimestampMixin):
    """A chat conversation (session)."""

    __tablename__ = "conversations"

    title: Mapped[str | None] = mapped_column(String(500))
    summary: Mapped[str | None] = mapped_column(Text)

    messages: Mapped[list["Message"]] = relationship(
        back_populates="conversation",
        cascade="all, delete-orphan",
        order_by="Message.created_at",
    )

    def __repr__(self) -> str:
        return f"<Conversation {self.id} title={self.title!r}>"


class Message(Base, UUIDPrimaryKeyMixin, TimestampMixin):
    """A single message in a conversation."""

    __tablename__ = "messages"

    conversation_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("conversations.id", ondelete="CASCADE"),
        nullable=False,
    )
    conversation: Mapped[Conversation] = relationship(back_populates="messages")

    role: Mapped[str] = mapped_column(String(20), nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)

    # Store citations, tool calls, and other structured data
    metadata_: Mapped[dict | None] = mapped_column("metadata", JSONB, default=dict)

    def __repr__(self) -> str:
        preview = self.content[:50] if self.content else ""
        return f"<Message role={self.role} {preview!r}>"
