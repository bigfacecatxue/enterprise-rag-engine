"""Cross-encoder reranker using BGE-reranker-v2-m3."""

from __future__ import annotations

from rag_engine.config import settings
from rag_engine.models.schemas import SearchResult


class Reranker:
    """Reranks search results using a cross-encoder model. Lazy-loads the model."""

    def __init__(self, model_name: str = "") -> None:
        self._model_name = model_name or settings.rerank_model
        self._model: object | None = None

    def _load_model(self) -> None:
        if self._model is None:
            from sentence_transformers import CrossEncoder

            self._model = CrossEncoder(self._model_name)

    def rerank(
        self,
        query: str,
        results: list[SearchResult],
        top_n: int = 5,
    ) -> list[SearchResult]:
        """Rerank search results using the cross-encoder.

        Returns the top_n results sorted by reranker score.
        """
        if not results:
            return []

        if len(results) <= top_n:
            return results

        self._load_model()

        pairs = [(query, r.text) for r in results]
        scores = self._model.predict(pairs)  # type: ignore[union-attr]

        # Pair results with reranker scores and sort descending
        scored = list(zip(results, scores, strict=True))
        scored.sort(key=lambda x: float(x[1]), reverse=True)

        reranked = []
        for result, score in scored[:top_n]:
            reranked.append(
                SearchResult(
                    chunk_id=result.chunk_id,
                    text=result.text,
                    score=float(score),
                    metadata=result.metadata,
                )
            )
        return reranked
