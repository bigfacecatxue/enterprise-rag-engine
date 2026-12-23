"""Reranker that keeps its scores on disk.

Local reranking takes most of a retrieval eval's time, and hosted reranking uses
up tokens. Saving each score lets a stopped run continue, and lets runs that
retrieve the same chunks share work.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from pathlib import Path

from rag_engine.retrieval.reranker import Reranker


class CachedReranker(Reranker):
    """A Reranker that only scores question/chunk pairs it has not seen."""

    def __init__(self, path: str | Path, model_name: str = "") -> None:
        super().__init__(model_name)
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(path)
        self._db.execute("CREATE TABLE IF NOT EXISTS scores (key TEXT PRIMARY KEY, score REAL)")

    def _key(self, query: str, text: str) -> str:
        return hashlib.sha256(json.dumps([self._model_name, query, text]).encode()).hexdigest()

    def _score(self, query: str, texts: list[str]) -> list[float]:
        keys = [self._key(query, t) for t in texts]
        known: dict[str, float] = {}
        for key in keys:
            row = self._db.execute("SELECT score FROM scores WHERE key = ?", (key,)).fetchone()
            if row:
                known[key] = row[0]

        missing = {k: t for k, t in zip(keys, texts, strict=True) if k not in known}
        if missing:
            scores = super()._score(query, list(missing.values()))
            new = dict(zip(missing, scores, strict=True))
            with self._db:
                self._db.executemany("INSERT OR REPLACE INTO scores VALUES (?, ?)", new.items())
            known.update(new)
        return [known[k] for k in keys]
