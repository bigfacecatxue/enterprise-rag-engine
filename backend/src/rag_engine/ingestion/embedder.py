"""Dense embeddings (FastEmbed, sentence-transformers or Voyage) + sparse BM25."""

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
    """Dense + sparse embeddings.

    Dense backend auto-detects: the Voyage API for "voyage-*" models,
    FastEmbed if the model is in its supported list (e.g. BAAI/bge-*),
    otherwise falls back to sentence-transformers
    (e.g. finance-tuned models like FinLang/finance-embeddings-investopedia).
    Sparse always uses FastEmbed (BM25). All models lazy-load.
    """

    def __init__(
        self,
        dense_model: str = "",
        sparse_model: str = "",
    ) -> None:
        self._dense_model_name = dense_model or settings.embedding_model
        self._sparse_model_name = sparse_model or settings.sparse_model
        self._dense_model: object | None = None
        self._dense_backend: str = ""  # "voyage", "fastembed" or "st"
        self._sparse_model: object | None = None

    def _load_dense(self) -> None:
        if self._dense_model is not None:
            return
        if self._dense_model_name.startswith("voyage-"):
            from rag_engine.ingestion.voyage import VoyageEmbeddings

            self._dense_model = VoyageEmbeddings(self._dense_model_name)
            self._dense_backend = "voyage"
            return

        from fastembed import TextEmbedding

        supported = {m["model"] for m in TextEmbedding.list_supported_models()}
        if self._dense_model_name in supported:
            self._dense_model = TextEmbedding(model_name=self._dense_model_name)
            self._dense_backend = "fastembed"
        else:
            from sentence_transformers import SentenceTransformer

            self._dense_model = SentenceTransformer(self._dense_model_name)
            self._dense_backend = "st"

    def _load_sparse(self) -> None:
        if self._sparse_model is None:
            from fastembed import SparseTextEmbedding

            self._sparse_model = SparseTextEmbedding(model_name=self._sparse_model_name)

    @property
    def dense_dim(self) -> int:
        """Vector size of the dense model."""
        self._load_dense()
        if self._dense_backend == "voyage":
            from rag_engine.ingestion.voyage import DIMENSION

            return DIMENSION
        if self._dense_backend == "fastembed":
            return self._dense_model.embedding_size  # type: ignore[union-attr]
        return self._dense_model.get_sentence_embedding_dimension()  # type: ignore[union-attr]

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch of texts using the dense model."""
        self._load_dense()
        if self._dense_backend == "voyage":
            return self._dense_model.embed(texts, "document")  # type: ignore[union-attr]
        if self._dense_backend == "fastembed":
            embeddings = list(self._dense_model.embed(texts))  # type: ignore[union-attr]
            return [
                e.tolist() if isinstance(e, np.ndarray) else list(e) for e in embeddings
            ]
        embs = self._dense_model.encode(  # type: ignore[union-attr]
            texts, normalize_embeddings=True, show_progress_bar=False,
        )
        return embs.tolist()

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
        if self._dense_backend == "voyage":
            return self._dense_model.embed([text], "query")[0]  # type: ignore[union-attr]
        if self._dense_backend == "fastembed":
            embeddings = list(self._dense_model.query_embed(text))  # type: ignore[union-attr]
            e = embeddings[0]
            return e.tolist() if isinstance(e, np.ndarray) else list(e)
        emb = self._dense_model.encode(  # type: ignore[union-attr]
            text, normalize_embeddings=True, show_progress_bar=False,
        )
        return emb.tolist()

    def embed_query_sparse(self, text: str) -> dict:
        """Embed a single query using the sparse model."""
        self._load_sparse()
        results = list(self._sparse_model.query_embed(text))  # type: ignore[union-attr]
        r = results[0]
        return {
            "indices": r.indices.tolist(),
            "values": r.values.tolist(),
        }
