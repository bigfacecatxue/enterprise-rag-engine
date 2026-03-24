"""Cache layer for parsed PDF texts to avoid expensive re-parsing."""

from __future__ import annotations

import json
import logging
from pathlib import Path

logger = logging.getLogger(__name__)


def load_cached_texts(cache_dir: str, document_id: str) -> list[str] | None:
    """Load cached page texts for a document. Returns None on miss or error."""
    cache_path = Path(cache_dir) / f"{document_id}.json"
    if not cache_path.exists():
        logger.debug("Parse cache miss: %s", document_id)
        return None
    try:
        data = json.loads(cache_path.read_text(encoding="utf-8"))
        if data.get("format") != "pymupdf4llm":
            logger.info("Stale cache (old parser format), re-parsing: %s", document_id)
            return None
        texts = data["texts"]
        logger.info("Parse cache hit: %s (%d pages)", document_id, len(texts))
        return texts
    except Exception:
        logger.warning("Failed to load parse cache for %s", document_id, exc_info=True)
        return None


def save_cached_texts(
    cache_dir: str, document_id: str, texts: list[str], source_file: str
) -> None:
    """Save parsed page texts to cache."""
    try:
        cache_path = Path(cache_dir) / f"{document_id}.json"
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "document_id": document_id,
            "source_file": source_file,
            "page_count": len(texts),
            "format": "pymupdf4llm",
            "texts": texts,
        }
        cache_path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        logger.debug("Saved parse cache: %s (%d pages)", document_id, len(texts))
    except Exception:
        logger.warning("Failed to save parse cache for %s", document_id, exc_info=True)
