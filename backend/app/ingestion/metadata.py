"""Metadata extractor — extracts structured metadata from documents."""

import json
import logging
import re
from datetime import date, datetime
from dataclasses import dataclass

from app.config import settings
from app.services.azure_openai import get_azure_chat_model

logger = logging.getLogger(__name__)

FIELD_NAMES = (
    "reference",
    "report_date",
    "report_date_raw",
    "client",
    "sinister_type",
    "machine",
    "expert",
)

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
    report_date_raw: str | None = None
    client: str | None = None
    sinister_type: str | None = None
    machine: str | None = None
    expert: str | None = None

    def to_dict(self) -> dict:
        return {
            "reference": self.reference,
            "report_date": self.report_date,
            "report_date_raw": self.report_date_raw,
            "client": self.client,
            "sinister_type": self.sinister_type,
            "machine": self.machine,
            "expert": self.expert,
        }


def _clean_value(value: str | None) -> str | None:
    if value is None:
        return None
    cleaned = re.sub(r"\s+", " ", value).strip(" \t:-–—")
    return cleaned or None


def _first_lines(text: str, limit: int = 20) -> list[str]:
    return [line.strip() for line in text.splitlines() if line.strip()][:limit]


def _find_first_match(patterns: list[str], text: str) -> str | None:
    for pattern in patterns:
        match = re.search(pattern, text, re.IGNORECASE | re.MULTILINE | re.DOTALL)
        if match:
            value = match.group(1) if match.groups() else match.group(0)
            cleaned = _clean_value(value)
            if cleaned:
                return cleaned
    return None


def _infer_sinister_type(text: str) -> str | None:
    lower_text = text.lower()
    keyword_map = [
        ("incendie", ["incendie", "feu", "brûl"]),
        ("dégât des eaux", ["dégât des eaux", "degat des eaux", "fuite d'eau", "inond"]),
        ("panne mécanique", ["défaillance", "panne", "désalign", "vibration", "usure", "roulement", "galet", "hydraul", "mécan", "mecan"]),
    ]
    for label, keywords in keyword_map:
        if any(keyword in lower_text for keyword in keywords):
            return label
    return None


def _infer_machine(text: str) -> str | None:
    lines = _first_lines(text, limit=10)
    for index, line in enumerate(lines):
        lower_line = line.lower()
        if "télésiège" in lower_line or "tele siege" in lower_line:
            candidate = line
            if index + 1 < len(lines):
                next_line = lines[index + 1]
                if len(next_line.split()) <= 3 and not re.match(r"^\d+\.", next_line):
                    candidate = f"{candidate} {next_line}"
            for separator in ("–", "—", "-", ":"):
                if separator in candidate:
                    candidate = candidate.split(separator, 1)[-1]
            return _clean_value(candidate)
        if "remontée mécanique" in lower_line or "remontee mecanique" in lower_line:
            candidate = line
            for separator in ("–", "—", "-", ":"):
                if separator in candidate:
                    candidate = candidate.split(separator, 1)[-1]
            return _clean_value(candidate)

    patterns = [
        r"(compresseur[^\n\r,;.]+)",
        r"(pompe[^\n\r,;.]+)",
        r"(groupe frigorifique[^\n\r,;.]+)",
    ]
    machine = _find_first_match(patterns, text)
    return machine


def _infer_reference(text: str, filename: str | None = None) -> str | None:
    patterns = [
        r"(?:réf(?:érence)?|reference|dossier|num[ée]ro)(?:\s+de\s+dossier)?\s*[:\-]?\s*([A-Z0-9][A-Z0-9\-/]{2,})",
        r"(?:rapport|expertise)\s*n[°ºo]\s*([A-Z0-9][A-Z0-9\-/]{2,})",
        r"(?:fiche|rapport)\s*([A-Z]{2,}-\d{2,})",
    ]
    reference = _find_first_match(patterns, text)
    if reference:
        return reference
    if filename:
        stem = re.sub(r"\.pdf$", "", filename, flags=re.IGNORECASE)
        stem_match = re.search(r"([A-Z]{2,}[-_]\d{2,}[A-Z0-9_-]*)", stem, re.IGNORECASE)
        if stem_match:
            return stem_match.group(1).replace("_", "-")
    return None


def _infer_report_date(text: str) -> tuple[str | None, str | None]:
    patterns = [
        r"(?:date|rapport du|établi le|redigé le|rédigé le)\s*[:\-]?\s*(\d{1,2}[/\-.]\d{1,2}[/\-.]\d{2,4})",
        r"(?:date|rapport du|établi le|redigé le|rédigé le)\s*[:\-]?\s*(\d{1,2}\s+[A-Za-zéèêëàâäîïôöùûüç]+\s+\d{4})",
        r"(\d{4}-\d{2}-\d{2})",
    ]
    candidate = _find_first_match(patterns, text)
    if not candidate:
        return None, None
    parsed, raw = parse_report_date(candidate)
    if parsed:
        return candidate, None
    return candidate, raw or candidate


def extract_deterministic_metadata(first_pages_text: str, filename: str | None = None) -> DocumentMetadata:
    """Extract metadata from the first pages without relying on the LLM."""
    header_blob = "\n".join(_first_lines(first_pages_text, limit=20))
    full_blob = first_pages_text

    report_date, report_date_raw = _infer_report_date(header_blob)
    if report_date is None and report_date_raw is None:
        report_date, report_date_raw = _infer_report_date(full_blob)

    return DocumentMetadata(
        reference=_infer_reference(header_blob, filename=filename) or _infer_reference(full_blob, filename=filename),
        report_date=report_date,
        report_date_raw=report_date_raw,
        client=_find_first_match(
            [
                r"\b(?:client|assuré|assuree|compagnie|société|societe)\b\s*[:\-]\s*([^.\n\r]+)",
            ],
            header_blob,
        ),
        sinister_type=_infer_sinister_type(header_blob) or _infer_sinister_type(full_blob),
        machine=_infer_machine(header_blob) or _infer_machine(full_blob),
        expert=_find_first_match(
            [
                r"(?:expert|expert(e)?|expert rédacteur|expert redacteur)\s*[:\-]?\s*([^.\n\r]+)",
                r"(?:rédigé par|redige par)\s+([^.\n\r]+)",
            ],
            header_blob,
        ),
    )


def extract_metadata_from_text(first_pages_text: str) -> DocumentMetadata:
    """Backward-compatible alias for deterministic first-pass extraction."""
    return extract_deterministic_metadata(first_pages_text)


def _extract_metadata_dict(meta: DocumentMetadata) -> dict:
    return meta.to_dict()


def _merge_metadata(base: DocumentMetadata, override: DocumentMetadata) -> DocumentMetadata:
    merged = DocumentMetadata(**base.to_dict())
    for field_name in FIELD_NAMES:
        if getattr(merged, field_name, None) is None:
            setattr(merged, field_name, getattr(override, field_name, None))
    return merged


def _normalize_report_date_field(metadata_obj: DocumentMetadata) -> None:
    if metadata_obj.report_date and metadata_obj.report_date_raw is None:
        parsed, raw = parse_report_date(metadata_obj.report_date)
        if parsed:
            metadata_obj.report_date = parsed.isoformat()
        elif raw:
            metadata_obj.report_date = None
            metadata_obj.report_date_raw = raw
    elif metadata_obj.report_date is None and metadata_obj.report_date_raw:
        parsed, raw = parse_report_date(metadata_obj.report_date_raw)
        if parsed:
            metadata_obj.report_date = parsed.isoformat()
            metadata_obj.report_date_raw = None
        elif raw:
            metadata_obj.report_date_raw = raw


def _safe_metadata_from_dict(data: dict) -> DocumentMetadata:
    metadata = DocumentMetadata(
        reference=data.get("reference"),
        report_date=data.get("report_date"),
        report_date_raw=data.get("report_date_raw"),
        client=data.get("client"),
        sinister_type=data.get("sinister_type"),
        machine=data.get("machine"),
        expert=data.get("expert"),
    )
    _normalize_report_date_field(metadata)
    return metadata


def parse_llm_metadata_response(response_text: str) -> DocumentMetadata:
    """Parse the JSON response from the LLM metadata extraction.

    Args:
        response_text: Raw text response from the LLM.

    Returns:
        Parsed DocumentMetadata.
    """
    start = response_text.find("{")
    end = response_text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        logger.warning("No JSON found in LLM response: %s", response_text[:200])
        return DocumentMetadata()

    try:
        data = json.loads(response_text[start : end + 1])
    except json.JSONDecodeError as exc:
        logger.warning("Failed to parse LLM JSON: %s", exc)
        return DocumentMetadata()

    return _safe_metadata_from_dict(data)


def build_extraction_prompt(text: str) -> str:
    """Build the metadata extraction prompt for the LLM."""
    # Limit to the first few thousand chars so the first pages stay in context.
    truncated = text[:4000]
    return EXTRACTION_PROMPT.format(text=truncated)


def parse_report_date(value: str | None) -> tuple[date | None, str | None]:
    """Parse a report date into a Python ``date`` with raw fallback."""
    if value is None:
        return None, None

    cleaned = value.strip()
    if not cleaned:
        return None, None

    formats = (
        "%Y-%m-%d",
        "%d/%m/%Y",
        "%d-%m-%Y",
        "%d.%m.%Y",
        "%d/%m/%y",
        "%d-%m-%y",
    )
    for fmt in formats:
        try:
            return datetime.strptime(cleaned, fmt).date(), None
        except ValueError:
            continue

    month_names = {
        "janvier": 1,
        "fevrier": 2,
        "février": 2,
        "mars": 3,
        "avril": 4,
        "mai": 5,
        "juin": 6,
        "juillet": 7,
        "aout": 8,
        "août": 8,
        "septembre": 9,
        "octobre": 10,
        "novembre": 11,
        "decembre": 12,
        "décembre": 12,
    }
    long_match = re.match(r"^(\d{1,2})\s+([A-Za-zéèêëàâäîïôöùûüç]+)\s+(\d{4})$", cleaned)
    if long_match:
        day_str, month_label, year_str = long_match.groups()
        month = month_names.get(month_label.lower())
        if month is not None:
            try:
                return date(int(year_str), month, int(day_str)), None
            except ValueError:
                pass

    return None, cleaned


async def extract_all_metadata(
    text: str,
    filename: str,
    first_pages_text: str | None = None,
) -> dict:
    """Orchestrate metadata extraction with deterministic first-pass parsing.
    
    Args:
        text: The full text of the document.
        filename: Name of the original file.
        
    Returns:
        A dictionary containing the structured metadata fields.
    """
    logger.info("Extracting metadata for %s...", filename)
    metadata_source_text = first_pages_text or text
    deterministic_obj = extract_deterministic_metadata(metadata_source_text, filename)
    if settings.app_env == "test":
        return _extract_metadata_dict(deterministic_obj)

    if all(getattr(deterministic_obj, field) for field in ("reference", "report_date", "client", "expert", "machine", "sinister_type")):
        return _extract_metadata_dict(deterministic_obj)

    try:
        llm = get_azure_chat_model(model_type="grading")
        prompt = build_extraction_prompt(metadata_source_text)
        response = await llm.ainvoke(prompt)
        llm_obj = parse_llm_metadata_response(response.content)
        merged_obj = _merge_metadata(deterministic_obj, llm_obj)
        _normalize_report_date_field(merged_obj)
        return _extract_metadata_dict(merged_obj)
    except Exception as exc:
        logger.error("Failed LLM extraction for %s: %s. Using deterministic extraction.", filename, exc)
        return _extract_metadata_dict(deterministic_obj)
