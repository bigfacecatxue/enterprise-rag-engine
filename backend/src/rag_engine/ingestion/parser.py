"""PDF parsing using pdfplumber (lightweight, excellent table extraction)."""

from __future__ import annotations

import hashlib
from pathlib import Path


def generate_document_id(file_path: str, company_name: str = "") -> str:
    """Generate a deterministic document ID from file path and company name."""
    key = f"{Path(file_path).name}:{company_name}"
    return hashlib.sha256(key.encode()).hexdigest()[:16]


def parse_pdf(file_path: str) -> list[str]:
    """Parse a PDF file and return a list of text elements (one per page).

    Uses pdfplumber's extract_text() which preserves reading order and
    table layout including numerical values. Works well for digitally-generated
    PDFs (SEC filings, reports).
    """
    import pdfplumber

    texts: list[str] = []
    with pdfplumber.open(file_path) as pdf:
        for page in pdf.pages:
            text = page.extract_text()
            if text and text.strip():
                texts.append(text)
    return texts
