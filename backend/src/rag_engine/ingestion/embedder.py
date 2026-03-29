"""Embedding via FastEmbed (dense + sparse)."""

from __future__ import annotations

import re

import numpy as np

from rag_engine.config import settings


def strip_markdown_for_embedding(text: str) -> str:
    """Convert markdown to plain text for embedding models.

    Tables are linearized to natural language (e.g., "Revenue: $100M, Year: 2022")
    for better semantic similarity. Remaining markdown syntax is stripped.
    """
    from rag_engine.utils.table import linearize_tables_in_text

    # Linearize tables first (cleans <br> and bold within cells)
    text = linearize_tables_in_text(text)
    # Remove remaining HTML tags
    text = re.sub(r"<[^>]+>", " ", text)
    # Remove bold/italic
    text = re.sub(r"\*{1,3}", "", text)
    # Remove any remaining table separator rows
    text = re.sub(r"\|[-:\s]+\|[-:\s|]+", " ", text)
    # Replace any remaining pipes with spaces
    text = text.replace("|", " ")
    # Remove heading markers
    text = re.sub(r"^#{1,6}\s+", "", text, flags=re.MULTILINE)
    # Collapse whitespace
    return " ".join(text.split())


class Embedder:
    """Wraps FastEmbed for dense and sparse embeddings. Lazy-loads models."""

    def __init__(
        self,
        dense_model: str = "",
        sparse_model: str = "",
    ) -> None:
        self._dense_model_name = dense_model or settings.embedding_model
        self._sparse_model_name = sparse_model or settings.sparse_model
        self._dense_model: object | None = None
        self._sparse_model: object | None = None

    def _load_dense(self) -> None:
        if self._dense_model is None:
            from fastembed import TextEmbedding

            self._dense_model = TextEmbedding(model_name=self._dense_model_name)

    def _load_sparse(self) -> None:
        if self._sparse_model is None:
            from fastembed import SparseTextEmbedding

            self._sparse_model = SparseTextEmbedding(model_name=self._sparse_model_name)

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch of texts using the dense model."""
        self._load_dense()
        embeddings = list(self._dense_model.embed(texts))  # type: ignore[union-attr]
        return [e.tolist() if isinstance(e, np.ndarray) else list(e) for e in embeddings]

    def embed_sparse(self, texts: list[str]) -> list[dict]:
        """Embed a batch of texts using the sparse model.

        Returns list of dicts with 'indices' and 'values' keys.
        """
        self._load_sparse()
        results = list(self._sparse_model.embed(texts))  # type: ignore[union-attr]
        sparse_vectors = []
        for r in results:
            sparse_vectors.append({
                "indices": r.indices.tolist(),
                "values": r.values.tolist(),
            })
        return sparse_vectors

    def embed_query(self, text: str) -> list[float]:
        """Embed a single query using the dense model."""
        self._load_dense()
        embeddings = list(self._dense_model.query_embed(text))  # type: ignore[union-attr]
        e = embeddings[0]
        return e.tolist() if isinstance(e, np.ndarray) else list(e)

    def embed_query_sparse(self, text: str) -> dict:
        """Embed a single query using the sparse model."""
        self._load_sparse()
        results = list(self._sparse_model.query_embed(text))  # type: ignore[union-attr]
        r = results[0]
        return {
            "indices": r.indices.tolist(),
            "values": r.values.tolist(),
        }
