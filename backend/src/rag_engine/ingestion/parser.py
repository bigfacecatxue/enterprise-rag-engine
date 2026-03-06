"""PDF parsing using pdfminer (lightweight, no OCR dependencies)."""

from __future__ import annotations

import hashlib
from pathlib import Path


def generate_document_id(file_path: str, company_name: str = "") -> str:
    """Generate a deterministic document ID from file path and company name."""
    key = f"{Path(file_path).name}:{company_name}"
    return hashlib.sha256(key.encode()).hexdigest()[:16]


def parse_pdf(file_path: str) -> list[str]:
    """Parse a PDF file and return a list of text elements.

    Uses pdfminer directly for lightweight text extraction.
    Works well for text-based PDFs (SEC filings, reports).
    """
    from pdfminer.high_level import extract_pages  # noqa: I001
    from pdfminer.layout import LTTextContainer

    texts: list[str] = []
    for page_layout in extract_pages(file_path):
        page_texts: list[str] = []
        for element in page_layout:
            if isinstance(element, LTTextContainer):
                text = element.get_text().strip()
                if text:
                    page_texts.append(text)
        if page_texts:
            texts.append("\n".join(page_texts))
    return texts
