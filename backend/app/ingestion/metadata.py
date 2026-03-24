"""Metadata extractor — extracts structured metadata from documents using LLM."""

import json
import logging
import re
from dataclasses import dataclass

logger = logging.getLogger(__name__)

# Metadata extraction prompt for GPT-5.4 nano
EXTRACTION_PROMPT = """Analyse le texte suivant, extrait de la première page d'un rapport d'expertise industrielle.
Extrais les métadonnées structurées suivantes. Si une information n'est pas trouvée, renvoie null.

Texte :
---
{text}
---

Réponds UNIQUEMENT en JSON valide avec ce format exact :
{{
  "reference": "numéro de dossier ou référence du rapport",
  "report_date": "date du rapport (format YYYY-MM-DD si possible)",
  "client": "nom du client ou de l'assuré",
  "sinister_type": "type de sinistre (ex: panne mécanique, incendie, dégât des eaux...)",
  "machine": "machine ou équipement concerné",
  "expert": "nom de l'expert rédacteur"
}}"""


@dataclass
class DocumentMetadata:
    """Structured metadata extracted from a document."""

    reference: str | None = None
    report_date: str | None = None
    client: str | None = None
    sinister_type: str | None = None
    machine: str | None = None
    expert: str | None = None

    def to_dict(self) -> dict:
        return {
            "reference": self.reference,
            "report_date": self.report_date,
            "client": self.client,
            "sinister_type": self.sinister_type,
            "machine": self.machine,
            "expert": self.expert,
        }


def extract_metadata_from_text(first_pages_text: str) -> DocumentMetadata:
    """Extract metadata using regex patterns as a fallback (no LLM needed).

    This is used when the LLM is not available or for quick pre-extraction.
    """
    metadata = DocumentMetadata()

    # Reference patterns (common in French expertise reports)
    ref_patterns = [
        r"(?:R[éeè]f[éeè]rence|Dossier|N°)\s*[:\s]*([A-Z0-9\-/]+\d+)",
        r"(?:Rapport|Expertise)\s+n°\s*([A-Z0-9\-/]+)",
    ]
    for pattern in ref_patterns:
        match = re.search(pattern, first_pages_text, re.IGNORECASE)
        if match:
            metadata.reference = match.group(1).strip()
            break

    # Date patterns
    date_patterns = [
        r"(\d{1,2}[/\-.]\d{1,2}[/\-.]\d{2,4})",
        r"(\d{1,2}\s+(?:janvier|février|mars|avril|mai|juin|juillet|août|septembre|octobre|novembre|décembre)\s+\d{4})",
    ]
    for pattern in date_patterns:
        match = re.search(pattern, first_pages_text, re.IGNORECASE)
        if match:
            metadata.report_date = match.group(1).strip()
            break

    return metadata


def parse_llm_metadata_response(response_text: str) -> DocumentMetadata:
    """Parse the JSON response from the LLM metadata extraction.

    Args:
        response_text: Raw text response from the LLM.

    Returns:
        Parsed DocumentMetadata.
    """
    # Try to extract JSON from the response
    json_match = re.search(r"\{[^{}]*\}", response_text, re.DOTALL)
    if not json_match:
        logger.warning("No JSON found in LLM response: %s", response_text[:200])
        return DocumentMetadata()

    try:
        data = json.loads(json_match.group())
    except json.JSONDecodeError as exc:
        logger.warning("Failed to parse LLM JSON: %s", exc)
        return DocumentMetadata()

    return DocumentMetadata(
        reference=data.get("reference"),
        report_date=data.get("report_date"),
        client=data.get("client"),
        sinister_type=data.get("sinister_type"),
        machine=data.get("machine"),
        expert=data.get("expert"),
    )


def build_extraction_prompt(text: str) -> str:
    """Build the metadata extraction prompt for the LLM."""
    # Limit to first ~2000 chars (usually covers the first page)
    truncated = text[:2000]
    return EXTRACTION_PROMPT.format(text=truncated)


async def extract_all_metadata(text: str, filename: str) -> dict:
    """Orchestrate the metadata extraction using Azure OpenAI with regex fallback.
    
    Args:
        text: The full text of the document.
        filename: Name of the original file.
        
    Returns:
        A dictionary containing the structured metadata fields.
    """
    from app.services.azure_openai import get_azure_chat_model
    from app.config import settings

    logger.info("Extracting metadata for %s...", filename)
    
    # Extract structural hints from text (e.g. typical headers)
    # Using grading/nano model because this is a simple extraction task
    llm = get_azure_chat_model(model_type="grading")
    prompt = build_extraction_prompt(text)
    
    try:
        # LLM Invocation
        response = await llm.ainvoke(prompt)
        metadata_obj = parse_llm_metadata_response(response.content)
        
        # Merge with regex fallback for missing fields
        fallback_obj = extract_metadata_from_text(text)
        
        if not metadata_obj.reference and fallback_obj.reference:
            metadata_obj.reference = fallback_obj.reference
        if not metadata_obj.report_date and fallback_obj.report_date:
            metadata_obj.report_date = fallback_obj.report_date
            
    except Exception as exc:
        logger.error("Failed LLM extraction for %s: %s. Using regex fallback.", filename, exc)
        metadata_obj = extract_metadata_from_text(text)
    
    return metadata_obj.to_dict()
