"""Azure OpenAI Service wrapper with rate limiting and retry logic."""

import logging
from typing import Literal

from langchain_openai import AzureChatOpenAI, AzureOpenAIEmbeddings
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from app.config import settings

logger = logging.getLogger(__name__)


class AzureOpenAIServiceError(Exception):
    """Base exception for Azure OpenAI service errors."""
    pass


@retry(
    wait=wait_exponential(multiplier=1, min=2, max=10),
    stop=stop_after_attempt(5),
    retry=retry_if_exception_type(Exception),
    before_sleep=lambda rs: logger.warning(
        "Azure API error: %s. Retrying in %s seconds...",
        repr(rs.outcome.exception() if rs.outcome else "Unknown"),
        rs.next_action.sleep,
    ),
)
def get_azure_chat_model(
    model_type: Literal["agent", "grading"] = "agent",
    temperature: float = 0.0,
) -> AzureChatOpenAI:
    """Get an initialized AzureChatOpenAI model with retries for rate limits.

    Args:
        model_type: "agent" (GPT-5.4 mini) or "grading" (GPT-5.4 nano).
        temperature: Model temperature (default: 0.0 for deterministic output).

    Returns:
        Configured AzureChatOpenAI instance.
    """
    deployment_name = (
        settings.azure_openai_agent_deployment
        if model_type == "agent"
        else settings.azure_openai_grading_deployment
    )

    if not settings.azure_openai_api_key or not settings.azure_openai_endpoint:
        logger.warning("Azure OpenAI credentials are not set. Using mock LLM for testing.")
        # Return a misconfigured client that will fail if actually called, but allows
        # the app to start up for tests that mock the invoke method.
        return AzureChatOpenAI(
            azure_endpoint="https://mock.openai.azure.com/",
            api_key="mock",
            api_version=settings.azure_openai_api_version,
            azure_deployment=deployment_name,
            temperature=temperature,
            max_retries=3,
            timeout=30.0,
        )

    return AzureChatOpenAI(
        azure_endpoint=settings.azure_openai_endpoint,
        api_key=settings.azure_openai_api_key,
        api_version=settings.azure_openai_api_version,
        azure_deployment=deployment_name,
        temperature=temperature,
        max_retries=3,
        timeout=30.0,
    )


@retry(
    wait=wait_exponential(multiplier=1, min=2, max=10),
    stop=stop_after_attempt(5),
    retry=retry_if_exception_type(Exception),
    before_sleep=lambda rs: logger.warning(
        "Azure Embeddings API error: %s. Retrying in %s seconds...",
        repr(rs.outcome.exception() if rs.outcome else "Unknown"),
        rs.next_action.sleep,
    ),
)
def get_azure_embeddings_model() -> AzureOpenAIEmbeddings:
    """Get an initialized AzureOpenAIEmbeddings model with text-embedding-3-small."""
    endpoint = settings.azure_openai_embedding_endpoint or settings.azure_openai_endpoint

    if not settings.azure_openai_api_key or not endpoint:
        logger.warning("Azure OpenAI credentials are not set. Using mock Embeddings.")
        return AzureOpenAIEmbeddings(
            azure_endpoint="https://mock.openai.azure.com/",
            api_key="mock",
            api_version=settings.azure_openai_api_version,
            azure_deployment=settings.azure_openai_embedding_deployment,
        )

    return AzureOpenAIEmbeddings(
        azure_endpoint=endpoint,
        api_key=settings.azure_openai_api_key,
        api_version=settings.azure_openai_api_version,
        azure_deployment=settings.azure_openai_embedding_deployment,
        chunk_size=16,  # Batching limit
        max_retries=3,
        timeout=30.0,
    )
