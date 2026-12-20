from unittest.mock import MagicMock, patch

import numpy as np

from rag_engine.models.schemas import ChunkMetadata, SearchResult


def _make_result(chunk_id, text, score):
    return SearchResult(
        chunk_id=chunk_id,
        text=text,
        score=score,
        metadata=ChunkMetadata(
            document_id="doc1",
            source_file="test.pdf",
            page_number=1,
        ),
    )


@patch("rag_engine.retrieval.reranker.settings")
def test_rerank_ordering(mock_settings):
    """Reranker should reorder results by cross-encoder score."""
    mock_settings.rerank_model = "test-reranker"

    from rag_engine.retrieval.reranker import Reranker

    reranker = Reranker(model_name="test-reranker")
    mock_model = MagicMock()
    # Simulate cross-encoder scores: item 2 > item 0 > item 1
    mock_model.predict.return_value = np.array([0.5, 0.2, 0.9])
    reranker._model = mock_model

    results = [
        _make_result("c1", "Text A", 0.8),
        _make_result("c2", "Text B", 0.7),
        _make_result("c3", "Text C", 0.6),
    ]

    reranked = reranker.rerank("test query", results, top_n=2)

    assert len(reranked) == 2
    assert reranked[0].chunk_id == "c3"  # Highest cross-encoder score
    assert reranked[1].chunk_id == "c1"


@patch("rag_engine.retrieval.reranker.settings")
def test_rerank_empty_results(mock_settings):
    """Reranker should handle empty result list."""
    mock_settings.rerank_model = "test-reranker"

    from rag_engine.retrieval.reranker import Reranker

    reranker = Reranker(model_name="test-reranker")
    result = reranker.rerank("test query", [], top_n=5)
    assert result == []


@patch("rag_engine.retrieval.reranker.settings")
def test_rerank_fewer_than_top_n_still_sorts(mock_settings):
    """With fewer results than top_n, all come back, best first."""
    mock_settings.rerank_batch_size = 1

    from rag_engine.retrieval.reranker import Reranker

    reranker = Reranker(model_name="test-reranker")
    reranker._model = MagicMock()
    reranker._model.predict.return_value = np.array([0.1, 0.9])
    results = [_make_result("c1", "Text A", 0.8), _make_result("c2", "Text B", 0.7)]

    reranked = reranker.rerank("test query", results, top_n=5)
    assert [r.chunk_id for r in reranked] == ["c2", "c1"]


def test_rerank_models_use_voyage():
    """"rerank-*" goes to Voyage with the query and texts, and results are sorted."""
    from rag_engine.retrieval.reranker import Reranker

    with patch("rag_engine.ingestion.voyage.VoyageReranker") as voyage:
        voyage.return_value.score.return_value = [0.1, 0.9]
        results = [_make_result("c1", "Text A", 0.8), _make_result("c2", "Text B", 0.7)]
        reranked = Reranker(model_name="rerank-3").rerank("q", results, top_n=1)

    voyage.assert_called_once_with("rerank-3")
    voyage.return_value.score.assert_called_once_with("q", ["Text A", "Text B"])
    assert [(r.chunk_id, r.score) for r in reranked] == [("c2", 0.9)]
