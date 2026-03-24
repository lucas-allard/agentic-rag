"""Regression tests ensuring pytest only touches the dedicated test database."""

from __future__ import annotations

import uuid

import pytest
from sqlalchemy import create_engine, text
from sqlalchemy.engine import make_url

from app.config import settings
from app.database import async_session
from app.models.document import Document


def _dev_document_count() -> int:
    dev_url = make_url(settings.database_url).set(drivername="postgresql+psycopg2")
    with create_engine(dev_url).connect() as conn:
        return conn.execute(text("SELECT COUNT(*) FROM documents")).scalar_one()


@pytest.mark.asyncio
async def test_test_database_does_not_touch_dev_database():
    """Writing through the app session should hit the test DB only."""
    before = _dev_document_count()

    async with async_session() as session:
        session.add(
            Document(
                filename=f"isolation-{uuid.uuid4()}.pdf",
                filepath=f"/tmp/isolation-{uuid.uuid4()}.pdf",
                file_hash=uuid.uuid4().hex,
                page_count=1,
                is_scanned=False,
                reference="ISO-001",
            )
        )
        await session.commit()

    after = _dev_document_count()
    assert after == before
