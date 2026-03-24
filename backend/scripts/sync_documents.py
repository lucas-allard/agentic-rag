"""Synchronize the local PDF corpus with the database."""

from __future__ import annotations

import asyncio
import logging
import os
import sys
from pathlib import Path

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from app.database import async_session
from app.ingestion.service import sync_directory_documents
from app.services.azure_openai import get_azure_embeddings_model

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


async def sync_documents(directory_path: str = "data/documents") -> None:
    """Synchronize the PDF corpus, preserving document identity where possible."""
    abs_dir = Path(directory_path).resolve()
    if not abs_dir.exists():
        logger.error("Directory %s does not exist.", abs_dir)
        return

    logger.info("Starting synchronization for %s", abs_dir)
    embedder = get_azure_embeddings_model()

    async with async_session() as session:
        summary = await sync_directory_documents(
            session,
            abs_dir,
            embedder=embedder,
        )
        logger.info(
            "Synchronization finished: added=%s updated=%s reactivated=%s archived=%s skipped=%s",
            summary.added,
            summary.updated,
            summary.reactivated,
            summary.archived,
            summary.skipped,
        )


if __name__ == "__main__":
    default_dir = os.path.join(os.path.dirname(__file__), "..", "data", "documents")
    target_dir = sys.argv[1] if len(sys.argv) > 1 else default_dir
    asyncio.run(sync_documents(target_dir))
