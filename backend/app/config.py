"""Application configuration loaded from environment variables."""

from pydantic import Field
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """Central configuration for the Agentic RAG application."""

    model_config = {"env_file": ".env", "env_file_encoding": "utf-8", "extra": "ignore"}

    # ── PostgreSQL ──────────────────────────────────────
    database_url: str = Field(
        default="postgresql+asyncpg://agentic_rag:changeme@localhost:5432/agentic_rag",
        alias="DATABASE_URL",
    )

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
    embedding_dimensions: int = 1536

    @property
    def sync_database_url(self) -> str:
        """Synchronous database URL for Alembic migrations."""
        return self.database_url.replace("postgresql+asyncpg", "postgresql+psycopg2")


settings = Settings()
