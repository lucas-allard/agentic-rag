"""PDF document loader — loads files and detects if they are scanned or text-based."""

import hashlib
import logging
from dataclasses import dataclass, field
from pathlib import Path

import fitz  # PyMuPDF

logger = logging.getLogger(__name__)


@dataclass
class LoadedDocument:
    """Represents a loaded PDF file ready for parsing."""

    filepath: str
    filename: str
    file_hash: str
    page_count: int
    is_scanned: bool
    raw_pages: list[dict] = field(default_factory=list)  # [{page_num, text, ...}]


def compute_file_hash(filepath: str | Path) -> str:
    """Compute SHA-256 hash of a file."""
    sha256 = hashlib.sha256()
    with open(filepath, "rb") as f:
        for block in iter(lambda: f.read(8192), b""):
            sha256.update(block)
    return sha256.hexdigest()


def is_scanned_pdf(doc: fitz.Document, threshold: float = 0.1) -> bool:
    """Detect if a PDF is scanned (image-based) vs text-based.

    Heuristic: if fewer than ``threshold`` fraction of pages have
    extractable text (> 50 chars), the document is likely scanned.
    """
    if doc.page_count == 0:
        return False

    pages_with_text = 0
    for page in doc:
        text = page.get_text("text").strip()
        if len(text) > 50:
            pages_with_text += 1

    ratio = pages_with_text / doc.page_count
    return ratio < threshold


def load_pdf(filepath: str | Path) -> LoadedDocument:
    """Load a single PDF file and extract raw page text.

    Args:
        filepath: Path to the PDF file.

    Returns:
        A LoadedDocument with raw page texts and metadata.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If the file is not a valid PDF.
    """
    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {filepath}")
    if path.suffix.lower() != ".pdf":
        raise ValueError(f"Not a PDF file: {filepath}")

    file_hash = compute_file_hash(path)

    try:
        doc = fitz.open(str(path))
    except Exception as exc:
        raise ValueError(f"Failed to open PDF {filepath}: {exc}") from exc

    scanned = is_scanned_pdf(doc)

    raw_pages: list[dict] = []
    for page_num, page in enumerate(doc):
        text = page.get_text("text").strip()
        raw_pages.append({
            "page_num": page_num + 1,  # 1-indexed
            "text": text,
            "width": page.rect.width,
            "height": page.rect.height,
        })

    loaded = LoadedDocument(
        filepath=str(path.resolve()),
        filename=path.name,
        file_hash=file_hash,
        page_count=doc.page_count,
        is_scanned=scanned,
        raw_pages=raw_pages,
    )
    doc.close()

    logger.info(
        "Loaded %s (%d pages, scanned=%s)",
        path.name,
        loaded.page_count,
        loaded.is_scanned,
    )
    return loaded


def load_directory(directory: str | Path) -> list[LoadedDocument]:
    """Load all PDF files from a directory.

    Args:
        directory: Path to the directory containing PDF files.

    Returns:
        List of LoadedDocument instances.
    """
    dir_path = Path(directory)
    if not dir_path.is_dir():
        raise NotADirectoryError(f"Not a directory: {directory}")

    documents: list[LoadedDocument] = []
    pdf_files = sorted(dir_path.glob("**/*.pdf"))

    for pdf_path in pdf_files:
        try:
            doc = load_pdf(pdf_path)
            documents.append(doc)
        except (ValueError, FileNotFoundError) as exc:
            logger.warning("Skipping %s: %s", pdf_path.name, exc)

    logger.info("Loaded %d documents from %s", len(documents), directory)
    return documents
