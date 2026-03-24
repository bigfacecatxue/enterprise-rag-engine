"""PDF parsing using pymupdf4llm (markdown output with table structure)."""

from __future__ import annotations

import hashlib
from pathlib import Path


def generate_document_id(file_path: str, company_name: str = "") -> str:
    """Generate a deterministic document ID from file path and company name."""
    key = f"{Path(file_path).name}:{company_name}"
    return hashlib.sha256(key.encode()).hexdigest()[:16]


def parse_pdf(file_path: str) -> list[str]:
    """Parse a PDF file and return a list of markdown texts (one per page).

    Uses pymupdf4llm to produce clean markdown with table formatting
    (| col | col | syntax). Works well for digitally-generated PDFs
    (SEC filings, reports).
    """
    import pymupdf4llm

    pages = pymupdf4llm.to_markdown(file_path, page_chunks=True)
    texts: list[str] = []
    for page in pages:
        text = page["text"]
        if text and text.strip():
            texts.append(text)
    return texts
