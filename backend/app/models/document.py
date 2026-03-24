"""Document model — represents an ingested file and its metadata."""

from datetime import date

from sqlalchemy import Boolean, Date, Index, String
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.models import Base, TimestampMixin, UUIDPrimaryKeyMixin


class Document(Base, UUIDPrimaryKeyMixin, TimestampMixin):
    """An ingested document (PDF report, expertise file, etc.)."""

    __tablename__ = "documents"

    # -- Core fields --
    filename: Mapped[str] = mapped_column(String(500), nullable=False)
    filepath: Mapped[str] = mapped_column(String(1000), nullable=False, unique=True)
    file_hash: Mapped[str] = mapped_column(String(64), nullable=False, unique=True)
    page_count: Mapped[int] = mapped_column(nullable=False, default=0)
    is_scanned: Mapped[bool] = mapped_column(nullable=False, default=False)
    is_active: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True, server_default="true")

    # -- Extracted metadata (extensible via JSONB) --
    reference: Mapped[str | None] = mapped_column(String(100))
    report_date: Mapped[date | None] = mapped_column(Date)
    client: Mapped[str | None] = mapped_column(String(300))
    sinister_type: Mapped[str | None] = mapped_column(String(200))
    machine: Mapped[str | None] = mapped_column(String(300))
    expert: Mapped[str | None] = mapped_column(String(200))
    extra_metadata: Mapped[dict] = mapped_column(JSONB, default=dict, server_default="{}")

    # -- Relationships --
    chunks: Mapped[list["Chunk"]] = relationship(  # noqa: F821
        back_populates="document", cascade="all, delete-orphan"
    )

    __table_args__ = (
        Index("ix_documents_reference", "reference"),
        Index("ix_documents_client", "client"),
        Index("ix_documents_sinister_type", "sinister_type"),
        Index("ix_documents_machine", "machine"),
        Index("ix_documents_report_date", "report_date"),
        Index("ix_documents_is_active", "is_active"),
    )

    def __repr__(self) -> str:
        return f"<Document {self.filename!r} ref={self.reference}>"
