"""V1 fiable schema updates

Revision ID: 2d7b6a2d5f76
Revises: e694bb61e177
Create Date: 2026-03-24 12:00:00.000000
"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql


# revision identifiers, used by Alembic.
revision: str = "2d7b6a2d5f76"
down_revision: Union[str, None] = "e694bb61e177"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.execute(
        """
        UPDATE documents
        SET report_date = NULL
        WHERE report_date IS NOT NULL AND btrim(report_date) = '';
        """
    )
    op.alter_column(
        "documents",
        "report_date",
        existing_type=sa.String(length=50),
        type_=sa.Date(),
        postgresql_using="""
        CASE
            WHEN report_date ~ '^\\d{4}-\\d{2}-\\d{2}$' THEN report_date::date
            WHEN report_date ~ '^\\d{2}/\\d{2}/\\d{4}$' THEN to_date(report_date, 'DD/MM/YYYY')
            WHEN report_date ~ '^\\d{2}-\\d{2}-\\d{4}$' THEN to_date(report_date, 'DD-MM-YYYY')
            WHEN report_date ~ '^\\d{2}\\.\\d{2}\\.\\d{4}$' THEN to_date(report_date, 'DD.MM.YYYY')
            ELSE NULL
        END
        """,
        existing_nullable=True,
    )

    op.execute(
        """
        CREATE OR REPLACE FUNCTION update_chunks_search_vector()
        RETURNS trigger AS $$
        BEGIN
            IF NEW.is_parent THEN
                NEW.search_vector := NULL;
            ELSE
                NEW.search_vector := to_tsvector('french', coalesce(NEW.content, ''));
            END IF;
            RETURN NEW;
        END;
        $$ LANGUAGE plpgsql;
        """
    )
    op.execute("DROP TRIGGER IF EXISTS trg_chunks_search_vector ON chunks;")
    op.execute(
        """
        CREATE TRIGGER trg_chunks_search_vector
        BEFORE INSERT OR UPDATE OF content, is_parent
        ON chunks
        FOR EACH ROW
        EXECUTE FUNCTION update_chunks_search_vector();
        """
    )
    op.execute(
        """
        UPDATE chunks
        SET search_vector = CASE
            WHEN is_parent THEN NULL
            ELSE to_tsvector('french', coalesce(content, ''))
        END;
        """
    )


def downgrade() -> None:
    op.execute("DROP TRIGGER IF EXISTS trg_chunks_search_vector ON chunks;")
    op.execute("DROP FUNCTION IF EXISTS update_chunks_search_vector();")
    op.alter_column(
        "documents",
        "report_date",
        existing_type=sa.Date(),
        type_=sa.String(length=50),
        postgresql_using="to_char(report_date, 'YYYY-MM-DD')",
        existing_nullable=True,
    )
