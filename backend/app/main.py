"""FastAPI application entry-point."""

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import settings


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup / shutdown lifecycle."""
    # Startup: verify database connectivity
    from app.database import engine

    async with engine.begin() as conn:
        from sqlalchemy import text

        await conn.execute(text("SELECT 1"))
    yield
    # Shutdown: dispose of connection pool
    await engine.dispose()


app = FastAPI(
    title="Agentic RAG — Zuhiatz Solutions",
    description="Assistant IA pour les archives d'expertise industrielle",
    version="0.1.0",
    lifespan=lifespan,
)

from app.api import chat, documents

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Restrict in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(chat.router)
app.include_router(documents.router)

@app.get("/health")
async def health_check():
    """Simple health check endpoint."""
    return {"status": "ok", "environment": settings.app_env}
