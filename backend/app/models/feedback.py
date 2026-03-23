"""Feedback model — user thumbs up/down on assistant messages."""

import uuid

from sqlalchemy import ForeignKey, String, Text
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import Mapped, mapped_column

from app.models import Base, TimestampMixin, UUIDPrimaryKeyMixin


class Feedback(Base, UUIDPrimaryKeyMixin, TimestampMixin):
    """Stores user feedback (👍/👎) on a specific assistant message."""

    __tablename__ = "feedback"

    message_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("messages.id", ondelete="CASCADE"),
        nullable=False,
    )
    rating: Mapped[int] = mapped_column(nullable=False)  # +1 or -1
    comment: Mapped[str | None] = mapped_column(Text)

    def __repr__(self) -> str:
        icon = "👍" if self.rating > 0 else "👎"
        return f"<Feedback {icon} message={self.message_id}>"
