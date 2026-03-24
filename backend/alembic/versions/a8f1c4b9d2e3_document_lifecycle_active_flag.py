"""Document lifecycle active flag

Revision ID: a8f1c4b9d2e3
Revises: 2d7b6a2d5f76
Create Date: 2026-03-24 14:30:00.000000
"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


revision: str = "a8f1c4b9d2e3"
down_revision: Union[str, None] = "2d7b6a2d5f76"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column(
        "documents",
        sa.Column("is_active", sa.Boolean(), nullable=False, server_default=sa.text("true")),
    )
    op.create_index("ix_documents_is_active", "documents", ["is_active"], unique=False)


def downgrade() -> None:
    op.drop_index("ix_documents_is_active", table_name="documents")
    op.drop_column("documents", "is_active")
