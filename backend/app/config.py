"""Application configuration loaded from environment variables."""

from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings


BACKEND_DIR = Path(__file__).resolve().parents[1]
DEFAULT_DOCUMENTS_ROOT = BACKEND_DIR / "data" / "documents"


class Settings(BaseSettings):
    """Central configuration for the Agentic RAG application."""

    model_config = {
        "env_file": str(BACKEND_DIR.parent / ".env"),
        "env_file_encoding": "utf-8",
        "extra": "ignore",
    }

    # ── PostgreSQL ──────────────────────────────────────
    database_url: str = Field(
        default="postgresql+asyncpg://agentic_rag:changeme@localhost:5432/agentic_rag",
        alias="DATABASE_URL",
    )
    database_url_test: str | None = Field(default=None, alias="DATABASE_URL_TEST")

    # ── Azure OpenAI ────────────────────────────────────
    azure_openai_endpoint: str = Field(default="", alias="AZURE_OPENAI_ENDPOINT")
    azure_openai_embedding_endpoint: str | None = Field(
        default=None, alias="AZURE_OPENAI_EMBEDDING_ENDPOINT"
    )
    azure_openai_api_key: str = Field(default="", alias="AZURE_OPENAI_API_KEY")
    azure_openai_api_version: str = Field(
        default="2025-04-01-preview", alias="AZURE_OPENAI_API_VERSION"
    )
    azure_openai_agent_deployment: str = Field(
        default="gpt-54-mini", alias="AZURE_OPENAI_AGENT_DEPLOYMENT"
    )
    azure_openai_grading_deployment: str = Field(
        default="gpt-54-nano", alias="AZURE_OPENAI_GRADING_DEPLOYMENT"
    )
    azure_openai_embedding_deployment: str = Field(
        default="text-embedding-3-small", alias="AZURE_OPENAI_EMBEDDING_DEPLOYMENT"
    )

    # ── LangSmith ──────────────────────────────────────
    langsmith_api_key: str = Field(default="", alias="LANGSMITH_API_KEY")
    langsmith_project: str = Field(
        default="agentic-rag-zuhiatz", alias="LANGSMITH_PROJECT"
    )

    # ── Application ────────────────────────────────────
    app_env: str = Field(default="development", alias="APP_ENV")
    agent_max_steps: int = Field(default=6, alias="AGENT_MAX_STEPS")
    chunk_size_child: int = Field(default=300, alias="CHUNK_SIZE_CHILD")
    chunk_size_parent: int = Field(default=1500, alias="CHUNK_SIZE_PARENT")
    chunk_overlap: int = Field(default=50, alias="CHUNK_OVERLAP")
    retrieval_top_k: int = Field(default=8, alias="RETRIEVAL_TOP_K")
    documents_root: str = Field(
        default=str(DEFAULT_DOCUMENTS_ROOT),
        alias="DOCUMENTS_ROOT",
    )
    source_excerpt_max_chars: int = Field(default=400, alias="SOURCE_EXCERPT_MAX_CHARS")
    embedding_dimensions: int = 1536

    @property
    def runtime_database_url(self) -> str:
        """Database URL used by the running application or tests."""
        if self.app_env == "test":
            if not self.database_url_test:
                raise ValueError("DATABASE_URL_TEST must be set when APP_ENV=test")
            return self.database_url_test
        return self.database_url

    @property
    def sync_database_url(self) -> str:
        """Synchronous database URL for Alembic migrations."""
        return self.runtime_database_url.replace("postgresql+asyncpg", "postgresql+psycopg2")


settings = Settings()
