"""Parent-child chunker for the RAG pipeline.

Implements a two-level chunking strategy:
- **Parent chunks** (~1500 tokens): large contextual blocks sent to the LLM.
- **Child chunks** (~300 tokens): small precise blocks indexed in pgvector.
"""

import logging
import re
import uuid
from dataclasses import dataclass, field

from app.config import settings

logger = logging.getLogger(__name__)


@dataclass
class ChunkData:
    """Represents a text chunk ready for embedding and storage."""

    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    content: str = ""
    token_count: int = 0
    page_start: int | None = None
    page_end: int | None = None
    section: str | None = None
    chunk_index: int = 0
    is_parent: bool = False
    parent_id: str | None = None


def estimate_tokens(text: str) -> int:
    """Rough token estimation: ~4 characters per token for French text."""
    return max(1, len(text) // 4)


def split_text_by_size(
    text: str,
    max_tokens: int,
    overlap_tokens: int = 0,
) -> list[str]:
    """Split text into chunks of approximately ``max_tokens`` tokens.

    Splits on sentence boundaries when possible.
    """
    if not text.strip():
        return []

    # Approximate char limits
    max_chars = max_tokens * 4
    overlap_chars = overlap_tokens * 4

    # Try to split on sentence boundaries
    sentences = re.split(r"(?<=[.!?])\s+", text)

    chunks: list[str] = []
    current_chunk: list[str] = []
    current_len = 0

    for sentence in sentences:
        sentence_len = len(sentence)
        if current_len + sentence_len > max_chars and current_chunk:
            chunks.append(" ".join(current_chunk))
            # Overlap: keep last few sentences
            if overlap_chars > 0:
                overlap_text = ""
                for s in reversed(current_chunk):
                    if len(overlap_text) + len(s) > overlap_chars:
                        break
                    overlap_text = s + " " + overlap_text
                current_chunk = [overlap_text.strip()] if overlap_text.strip() else []
                current_len = len(overlap_text)
            else:
                current_chunk = []
                current_len = 0
        current_chunk.append(sentence)
        current_len += sentence_len

    if current_chunk:
        chunks.append(" ".join(current_chunk))

    return chunks


def detect_sections(pages: list[dict]) -> list[dict]:
    """Try to detect section boundaries from page texts.

    Returns a list of {'section': str, 'text': str, 'page_start': int, 'page_end': int}.
    """
    # Simple heuristic: lines that are ALL CAPS or short and bold-like are section headers
    section_pattern = re.compile(
        r"^(?:[A-Z0-9ÀÂÄÉÈÊËÏÎÔÙÛÜŸÇŒÆ\s\-\./:]{5,80})$", re.MULTILINE
    )

    full_text = ""
    page_boundaries: list[int] = []  # char offset -> page number

    for page in pages:
        page_boundaries.append((len(full_text), page["page_num"]))
        full_text += page["text"] + "\n\n"

    def char_to_page(pos: int) -> int:
        """Map character position to page number."""
        result = 1
        for offset, page_num in page_boundaries:
            if offset <= pos:
                result = page_num
        return result

    # Find section headers
    headers = list(section_pattern.finditer(full_text))

    if not headers:
        # No sections detected — treat entire text as one section
        page_nums = [p["page_num"] for p in pages]
        return [{
            "section": None,
            "text": full_text.strip(),
            "page_start": min(page_nums) if page_nums else 1,
            "page_end": max(page_nums) if page_nums else 1,
        }]

    sections: list[dict] = []
    for i, header in enumerate(headers):
        section_name = header.group().strip()
        start = header.end()
        end = headers[i + 1].start() if i + 1 < len(headers) else len(full_text)
        section_text = full_text[start:end].strip()

        if len(section_text) < 20:
            continue

        sections.append({
            "section": section_name,
            "text": section_text,
            "page_start": char_to_page(header.start()),
            "page_end": char_to_page(end),
        })

    # Add text before first header if significant
    if headers and headers[0].start() > 100:
        preamble = full_text[: headers[0].start()].strip()
        if len(preamble) > 50:
            sections.insert(0, {
                "section": "En-tête",
                "text": preamble,
                "page_start": 1,
                "page_end": char_to_page(headers[0].start()),
            })

    return sections if sections else [{
        "section": None,
        "text": full_text.strip(),
        "page_start": min(p["page_num"] for p in pages) if pages else 1,
        "page_end": max(p["page_num"] for p in pages) if pages else 1,
    }]


def create_parent_child_chunks(
    pages: list[dict],
    parent_size: int | None = None,
    child_size: int | None = None,
    overlap: int | None = None,
) -> tuple[list[ChunkData], list[ChunkData]]:
    """Create parent and child chunks from document pages.

    Args:
        pages: List of page dicts with 'text' and 'page_num' keys.
        parent_size: Max tokens per parent chunk (default from settings).
        child_size: Max tokens per child chunk (default from settings).
        overlap: Token overlap between child chunks (default from settings).

    Returns:
        Tuple of (parent_chunks, child_chunks).
    """
    parent_size = parent_size or settings.chunk_size_parent
    child_size = child_size or settings.chunk_size_child
    overlap = overlap or settings.chunk_overlap

    sections = detect_sections(pages)

    parent_chunks: list[ChunkData] = []
    child_chunks: list[ChunkData] = []
    parent_index = 0

    for section in sections:
        # Split section text into parent-sized chunks
        parent_texts = split_text_by_size(section["text"], parent_size, overlap_tokens=0)

        for parent_text in parent_texts:
            if not parent_text.strip():
                continue

            parent = ChunkData(
                content=parent_text,
                token_count=estimate_tokens(parent_text),
                page_start=section["page_start"],
                page_end=section["page_end"],
                section=section["section"],
                chunk_index=parent_index,
                is_parent=True,
            )
            parent_chunks.append(parent)

            # Split parent into child chunks
            child_texts = split_text_by_size(parent_text, child_size, overlap_tokens=overlap)
            for child_idx, child_text in enumerate(child_texts):
                if not child_text.strip():
                    continue
                child = ChunkData(
                    content=child_text,
                    token_count=estimate_tokens(child_text),
                    page_start=section["page_start"],
                    page_end=section["page_end"],
                    section=section["section"],
                    chunk_index=child_idx,
                    is_parent=False,
                    parent_id=parent.id,
                )
                child_chunks.append(child)

            parent_index += 1

    logger.info(
        "Created %d parent chunks and %d child chunks",
        len(parent_chunks),
        len(child_chunks),
    )
    return parent_chunks, child_chunks
