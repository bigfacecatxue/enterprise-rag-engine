"""PDF parsing using unstructured."""

from __future__ import annotations

import hashlib
from pathlib import Path


def generate_document_id(file_path: str, company_name: str = "") -> str:
    """Generate a deterministic document ID from file path and company name."""
    key = f"{Path(file_path).name}:{company_name}"
    return hashlib.sha256(key.encode()).hexdigest()[:16]


def parse_pdf(file_path: str) -> list[str]:
    """Parse a PDF file and return a list of text elements.

    Uses unstructured's hi_res strategy for table extraction.
    Import is deferred so tests can mock this function without requiring system libs.
    """
    from unstructured.partition.pdf import partition_pdf

    elements = partition_pdf(filename=file_path, strategy="hi_res")
    texts: list[str] = []
    for el in elements:
        text = str(el).strip()
        if text:
            texts.append(text)
    return texts
