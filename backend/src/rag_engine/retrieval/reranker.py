"""Reranking with Voyage, or with a cross-encoder on this machine."""

from __future__ import annotations

from rag_engine.config import settings
from rag_engine.models.schemas import SearchResult


class Reranker:
    """Reranks search results: the Voyage API for "rerank-*" models, otherwise a
    local cross-encoder. Lazy-loads the model.
    """

    def __init__(self, model_name: str = "") -> None:
        self._model_name = model_name or settings.rerank_model
        self._model: object | None = None

    def _load_model(self) -> None:
        if self._model is not None:
            return
        if self._model_name.startswith("rerank-"):
            from rag_engine.ingestion.voyage import VoyageReranker

            self._model = VoyageReranker(self._model_name)
        else:
            from sentence_transformers import CrossEncoder

            self._model = CrossEncoder(self._model_name)

    def _score(self, query: str, texts: list[str]) -> list[float]:
        """Relevance of each text to the query."""
        self._load_model()
        if self._model_name.startswith("rerank-"):
            return self._model.score(query, texts)  # type: ignore[union-attr]
        scores = self._model.predict(  # type: ignore[union-attr]
            [(query, text) for text in texts], batch_size=settings.rerank_batch_size
        )
        return [float(s) for s in scores]

    def rerank(
        self,
        query: str,
        results: list[SearchResult],
        top_n: int = 5,
    ) -> list[SearchResult]:
        """Rerank search results with the model.

        Returns the top_n results sorted by reranker score.
        """
        if not results:
            return []

        scores = self._score(query, [r.text for r in results])

        # Pair results with reranker scores and sort descending
        scored = list(zip(results, scores, strict=True))
        scored.sort(key=lambda x: x[1], reverse=True)

        reranked = []
        for result, score in scored[:top_n]:
            reranked.append(
                SearchResult(
                    chunk_id=result.chunk_id,
                    text=result.text,
                    score=score,
                    metadata=result.metadata,
                )
            )
        return reranked
