"""Embedder — generates embeddings via Azure OpenAI and stores them in pgvector."""

import logging
from typing import Sequence

logger = logging.getLogger(__name__)

# Maximum batch size for Azure OpenAI embedding API
MAX_BATCH_SIZE = 16


def batch_texts(texts: Sequence[str], batch_size: int = MAX_BATCH_SIZE) -> list[list[str]]:
    """Split a list of texts into batches."""
    return [list(texts[i : i + batch_size]) for i in range(0, len(texts), batch_size)]
