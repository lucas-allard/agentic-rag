"""Agent tools — the 5 tools available to the ReAct agent."""

import json
import logging
from typing import Optional

from langchain_core.tools import tool

from app.database import async_session
from app.retrieval.hybrid_search import hybrid_search

logger = logging.getLogger(__name__)


@tool
async def search_documents(query: str, top_k: int = 5) -> str:
    """Search the expertise archives using hybrid search (semantic + full-text).

    Use this tool for any factual question that requires finding information
    in the industrial expertise reports.

    Args:
        query: The search query in natural language.
        top_k: Number of results to return (default 5).

    Returns:
        Formatted search results with document references and content.
    """
    logger.info("search_documents called: query=%r, top_k=%d", query, top_k)
    
    try:
        async with async_session() as session:
            results = await hybrid_search(session, query, top_k=top_k)
            
            if not results:
                return "Aucun document trouvé pour cette recherche."
                
            formatted = []
            for r in results:
                # Add citation reference inline in tool output so the LLM can cite it
                content = r.parent_content if r.parent_content else r.content
                cite = f"[Ref: {r.reference or r.filename}, Page: {r.page_start or 'N/A'}]"
                formatted.append(f"{cite}\n{content}\n")
                
            return "\n---\n".join(formatted)
            
    except Exception as exc:
        logger.error("Error in search_documents: %s", exc)
        return "Erreur lors de la recherche dans la base de données."


@tool
async def filter_by_metadata(
    reference: Optional[str] = None,
    client: Optional[str] = None,
    sinister_type: Optional[str] = None,
    machine: Optional[str] = None,
    date_from: Optional[str] = None,
    date_to: Optional[str] = None,
) -> str:
    """Filter documents by structured metadata fields.

    Use this tool when the user asks about specific clients, machines,
    time periods, or types of incidents.

    Args:
        reference: Exact document reference number.
        client: Client or insured party name.
        sinister_type: Type of incident (e.g., panne mécanique, incendie).
        machine: Machine or equipment name.
        date_from: Start date filter (YYYY-MM-DD).
        date_to: End date filter (YYYY-MM-DD).

    Returns:
        Filtered document results with metadata and content excerpts.
    """
    filters = {
        k: v
        for k, v in {
            "reference": reference,
            "client": client,
            "sinister_type": sinister_type,
            "machine": machine,
            "date_from": date_from,
            "date_to": date_to,
        }.items()
        if v is not None
    }
    logger.info("filter_by_metadata called: filters=%s", filters)
    
    try:
        # We use empty query "" to just filter, but hybrid_search expects a query.
        # If query is empty, semantic search will fail, so we'll use a generic terms.
        # Alternatively, we just use a generic query like "rapport d'expertise".
        async with async_session() as session:
            results = await hybrid_search(session, "rapport expertise", top_k=5, filters=filters)
            
            if not results:
                return "Aucun document trouvé avec ces filtres."
                
            formatted = []
            for r in results:
                content = r.parent_content if r.parent_content else r.content
                cite = f"[Ref: {r.reference or r.filename}, Page: {r.page_start}]"
                formatted.append(f"{cite}\n{content}\n")
                
            return "\n---\n".join(formatted)
            
    except Exception as exc:
        logger.error("Error in filter_by_metadata: %s", exc)
        return "Erreur lors de l'application des filtres."


@tool
def get_document_summary(document_reference: str) -> str:
    """Get a comprehensive summary of a specific document.

    Use this tool when the user asks to summarize a particular expertise report.

    Args:
        document_reference: The reference number or filename of the document.

    Returns:
        A structured summary of the document.
    """
    logger.info("get_document_summary called: ref=%r", document_reference)
    return (
        "Fonction de résumé global non encore implémentée. "
        "Vous pouvez utiliser search_documents avec le numéro de référence pour chercher des détails."
    )


@tool
def compare_documents(references: list[str]) -> str:
    """Compare multiple expertise documents to find similarities and differences.

    Use this tool when the user asks to compare incidents, causes, or outcomes
    across multiple files.

    Args:
        references: List of document reference numbers to compare.

    Returns:
        A comparative analysis of the specified documents.
    """
    logger.info("compare_documents called: refs=%s", references)
    return (
        "Comparaison non encore implémentée. "
        "Effectuez des recherches sur chaque document séparément."
    )


@tool
def ask_user_clarification(question: str) -> str:
    """Ask the user for clarification when the question is ambiguous.

    Use this tool when:
    - The user's question is vague or could have multiple interpretations.
    - You need more context (specific machine, date range, etc.).

    Args:
        question: The clarification question to ask the user.

    Returns:
        A message indicating that clarification is needed.
    """
    logger.info("ask_user_clarification called: question=%r", question)
    return f"[CLARIFICATION_NEEDED] {question}"


# Convenience list for graph construction
ALL_TOOLS = [
    search_documents,
    filter_by_metadata,
    get_document_summary,
    compare_documents,
    ask_user_clarification,
]
