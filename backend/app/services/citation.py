"""Citation engine — formats sources for the final user response."""

from app.agent.state import SourceCitation
from app.config import settings


def normalize_excerpt(text: str, max_chars: int | None = None) -> str:
    """Normalize and trim a source excerpt for UI and persistence."""
    cleaned = " ".join(text.split())
    if not cleaned:
        return ""

    limit = max_chars or settings.source_excerpt_max_chars
    if len(cleaned) <= limit:
        return cleaned
    return cleaned[: limit - 1].rstrip() + "…"


def dedupe_citations(citations: list[SourceCitation]) -> list[SourceCitation]:
    """Deduplicate citations while preserving order."""
    seen: set[tuple[str, int | None, int | None, str | None]] = set()
    deduped: list[SourceCitation] = []

    for cite in citations:
        identifier = (
            cite.document_id,
            cite.page_start,
            cite.page_end,
            cite.section,
        )
        if identifier in seen:
            continue
        seen.add(identifier)
        deduped.append(cite)

    return deduped


def compile_citations(citations: list[SourceCitation]) -> str:
    """Compile a list of citations into a readable markdown block.

    Args:
        citations: List of Citation objects.

    Returns:
        A formatted markdown string of citations.
    """
    if not citations:
        return ""

    result = "\n\n---\n**Sources :**\n"
    for idx, cite in enumerate(dedupe_citations(citations), 1):
        ref_str = cite.reference if cite.reference else cite.filename
        loc_str = ""
        if cite.page_start:
            loc_str += f", p.{cite.page_start}"
            if cite.page_end and cite.page_end != cite.page_start:
                loc_str += f"-{cite.page_end}"
        if cite.section:
            loc_str += f", section : {cite.section}"

        result += f"[{idx}] {ref_str}{loc_str}\n"

    return result


def append_citations_to_text(text: str, citations: list[SourceCitation]) -> str:
    """Append the compiled citations block to the generated text."""
    if not citations:
        return text

    # Remove existing sources block if the LLM hallucinated one
    if "Sources :" in text or "Sources:" in text:
        text = text.split("Sources :")[0].split("Sources:")[0].strip()
        if text.endswith("---"):
            text = text[:-3].strip()

    return text + compile_citations(citations)
