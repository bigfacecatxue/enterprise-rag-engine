"""Tests for the eval's on-disk reranker scores."""

from pathlib import Path
from unittest.mock import MagicMock

import numpy as np

from rag_engine.eval.rerank_cache import CachedReranker


def _reranker(path: Path, scores: list[float], model_name: str = "m") -> CachedReranker:
    reranker = CachedReranker(path, model_name=model_name)
    reranker._model = MagicMock()
    reranker._model.predict.return_value = np.array(scores)
    return reranker


def test_only_unseen_pairs_are_scored(tmp_path: Path) -> None:
    db = tmp_path / "cache" / "scores.db"
    assert _reranker(db, [0.1, 0.2])._score([("q", "a"), ("q", "b")]) == [0.1, 0.2]

    # A new process: "b" is known, "c" is not. Scores stay with their own chunk.
    second = _reranker(db, [0.9])
    assert second._score([("q", "c"), ("q", "b")]) == [0.9, 0.2]
    assert second._model.predict.call_args.args[0] == [("q", "c")]


def test_scores_are_separate_per_question_and_model(tmp_path: Path) -> None:
    db = tmp_path / "scores.db"
    _reranker(db, [0.1])._score([("q", "a")])
    assert _reranker(db, [0.5])._score([("other", "a")]) == [0.5]
    assert _reranker(db, [0.7], model_name="m2")._score([("q", "a")]) == [0.7]
