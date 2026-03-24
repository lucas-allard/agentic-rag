"""Citation engine — formats sources for the final user response."""

import copy

from app.agent.state import Citation


def compile_citations(citations: list[Citation]) -> str:
    """Compile a list of citations into a readable markdown block.

    Args:
        citations: List of Citation objects.

    Returns:
        A formatted markdown string of citations.
    """
    if not citations:
        return ""

    result = "\n\n---\n**Sources :**\n"
    seen: set[str] = set()

    for idx, cite in enumerate(citations, 1):
        # Build unique identifier for deduplication
        identifier = f"{cite.reference}_{cite.page_start}_{cite.section}"
        if identifier in seen:
            continue
        seen.add(identifier)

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


def append_citations_to_text(text: str, citations: list[Citation]) -> str:
    """Append the compiled citations block to the generated text."""
    if not citations:
        return text

    # Remove existing sources block if the LLM hallucinated one
    if "Sources :" in text or "Sources:" in text:
        text = text.split("Sources :")[0].split("Sources:")[0].strip()
        if text.endswith("---"):
            text = text[:-3].strip()

    return text + compile_citations(citations)
