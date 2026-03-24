"""Shared pytest fixtures and test database bootstrap."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest
import pytest_asyncio
from fastapi.testclient import TestClient
from dotenv import load_dotenv
from sqlalchemy import create_engine, text
from sqlalchemy.engine import make_url


BACKEND_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TEST_DB_NAME = "agentic_rag_test"


load_dotenv(REPO_ROOT / ".env", override=True)


def _default_test_database_url() -> str:
    base_url = os.environ.get(
        "DATABASE_URL",
        "postgresql+asyncpg://agentic_rag:changeme@localhost:5432/agentic_rag",
    )
    base = make_url(base_url)
    test_db_name = os.environ.get("TEST_DATABASE_NAME", DEFAULT_TEST_DB_NAME)
    return base.set(database=test_db_name).render_as_string(hide_password=False)


os.environ["APP_ENV"] = "test"
os.environ["DATABASE_URL_TEST"] = _default_test_database_url()


def _run_admin_sql(sql: str, database: str = "postgres") -> str:
    """Execute SQL inside the Dockerized Postgres container using its own credentials."""
    database_url = make_url(os.environ["DATABASE_URL"])
    container_name = os.environ.get("POSTGRES_CONTAINER", "agentic-rag-db")
    password = database_url.password or ""
    command_args = [
        "docker",
        "exec",
        "-e",
        f"PGPASSWORD={password}",
        container_name,
        "psql",
        "-U",
        database_url.username or "",
        "-d",
        database,
        "-v",
        "ON_ERROR_STOP=1",
        "-tAc",
        sql,
    ]
    result = subprocess.run(command_args, check=True, capture_output=True, text=True)
    return result.stdout.strip()


def _ensure_test_database_exists() -> None:
    test_url = make_url(os.environ["DATABASE_URL_TEST"])
    exists = _run_admin_sql(
        f"SELECT 1 FROM pg_database WHERE datname = '{test_url.database}'"
    )
    if exists != "1":
        _run_admin_sql(f'CREATE DATABASE "{test_url.database}"')


def _reset_test_schema() -> None:
    test_url = make_url(os.environ["DATABASE_URL_TEST"])
    _run_admin_sql("DROP SCHEMA IF EXISTS public CASCADE", database=test_url.database)
    _run_admin_sql("CREATE SCHEMA public", database=test_url.database)


def _build_test_schema() -> None:
    """Create the ORM schema and the full-text trigger inside the test database."""
    from app.models import Base
    from app.models.chunk import Chunk  # noqa: F401
    from app.models.conversation import Conversation, Message  # noqa: F401
    from app.models.document import Document  # noqa: F401
    from app.models.feedback import Feedback  # noqa: F401
    from app.config import settings as app_settings

    _run_admin_sql("CREATE EXTENSION IF NOT EXISTS vector", database=make_url(app_settings.sync_database_url).database)
    engine = create_engine(app_settings.sync_database_url)
    with engine.begin() as conn:
        Base.metadata.create_all(bind=conn)
        conn.execute(
            text(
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
        )
        conn.execute(text("DROP TRIGGER IF EXISTS trg_chunks_search_vector ON chunks;"))
        conn.execute(
            text(
                """
                CREATE TRIGGER trg_chunks_search_vector
                BEFORE INSERT OR UPDATE OF content, is_parent
                ON chunks
                FOR EACH ROW
                EXECUTE FUNCTION update_chunks_search_vector();
                """
            )
        )
        conn.execute(
            text(
                """
                UPDATE chunks
                SET search_vector = CASE
                    WHEN is_parent THEN NULL
                    ELSE to_tsvector('french', coalesce(content, ''))
                END;
                """
            )
        )


_ensure_test_database_exists()
_reset_test_schema()
_build_test_schema()


from app.database import async_session  # noqa: E402
from app.main import app  # noqa: E402


@pytest.fixture()
def client():
    """Shared FastAPI client bound to the isolated test database."""
    with TestClient(app) as test_client:
        yield test_client


@pytest_asyncio.fixture(autouse=True)
async def clean_test_database():
    """Keep each test function isolated inside the dedicated test database."""
    async with async_session() as session:
        await session.execute(
            text(
                "TRUNCATE TABLE feedback, messages, chunks, documents, conversations "
                "RESTART IDENTITY CASCADE"
            )
        )
        await session.commit()

    yield

    async with async_session() as session:
        await session.execute(
            text(
                "TRUNCATE TABLE feedback, messages, chunks, documents, conversations "
                "RESTART IDENTITY CASCADE"
            )
        )
        await session.commit()
