"""Tests for the Voyage embeddings and reranking clients."""

import json
from unittest.mock import patch

import httpx
import pytest

from rag_engine.ingestion.voyage import (
    FreeAllowanceError,
    VoyageEmbeddings,
    VoyageError,
    VoyageReranker,
)


@pytest.fixture
def voyage(tmp_path):
    """Factory: a client whose HTTP requests go to `handler`."""

    def make(handler, **kwargs):
        http = httpx.Client(transport=httpx.MockTransport(handler))
        options = {"api_key": "k", "usage_file": tmp_path / "usage.json", **kwargs}
        return VoyageEmbeddings("voyage-4-large", http=http, **options)

    with patch("rag_engine.ingestion.voyage.time.sleep"):
        yield make


def _ok(request):
    """Embed each text as [its length], returned out of order."""
    texts = json.loads(request.content)["input"]
    data = [{"index": i, "embedding": [float(len(t))]} for i, t in enumerate(texts)]
    return httpx.Response(200, json={"data": data[::-1], "usage": {"total_tokens": 10}})


def test_embeds_in_order_and_records_usage(voyage, tmp_path):
    client = voyage(_ok)
    assert client.embed(["a", "bb"], "document") == [[1.0], [2.0]]
    client.embed(["c"], "query")
    assert json.loads((tmp_path / "usage.json").read_text()) == {"voyage-4-large": 20}


def test_request_never_truncates_and_sets_input_type(voyage):
    bodies = []

    def handler(request):
        bodies.append(json.loads(request.content))
        return _ok(request)

    voyage(handler).embed(["q"], "query")
    assert bodies[0]["truncation"] is False
    assert bodies[0]["input_type"] == "query"


def test_stops_before_passing_the_free_budget(voyage):
    def handler(request):
        raise AssertionError("must not be sent")

    with pytest.raises(FreeAllowanceError):
        voyage(handler, token_budget=10).embed(["x" * 100], "document")


def test_large_input_is_split_across_requests(voyage):
    sizes = []

    def handler(request):
        sizes.append(len(json.loads(request.content)["input"]))
        return _ok(request)

    vectors = voyage(handler).embed(["x" * 90_000] * 5, "document")
    assert sizes == [2, 2, 1]
    assert len(vectors) == 5


def test_rate_limit_shrinks_the_request_until_it_fits(voyage):
    def handler(request):
        if len(json.loads(request.content)["input"]) > 1:
            return httpx.Response(429, text="too many tokens")
        return _ok(request)

    assert voyage(handler).embed(["a", "bb", "ccc"], "document") == [[1.0], [2.0], [3.0]]


def test_bad_request_fails_without_retrying(voyage):
    calls = []

    def handler(request):
        calls.append(1)
        return httpx.Response(401, text="bad key")

    with pytest.raises(VoyageError, match="401"):
        voyage(handler).embed(["a"], "document")
    assert len(calls) == 1


def test_missing_key_is_a_clear_error():
    with (
        patch("rag_engine.ingestion.voyage.settings.voyage_api_key", ""),
        pytest.raises(VoyageError, match="VOYAGE_API_KEY"),
    ):
        VoyageEmbeddings("voyage-4-large")


def _reranker(tmp_path, handler, **kwargs) -> VoyageReranker:
    http = httpx.Client(transport=httpx.MockTransport(handler))
    return VoyageReranker(
        "rerank-3", api_key="k", usage_file=tmp_path / "usage.json", http=http, **kwargs
    )


def test_rerank_scores_come_back_in_document_order(tmp_path):
    def handler(request):
        assert request.url.path == "/v1/rerank"
        body = json.loads(request.content)
        assert (body["query"], body["documents"]) == ("q", ["a", "b"])
        data = [{"index": 1, "relevance_score": 0.9}, {"index": 0, "relevance_score": 0.2}]
        return httpx.Response(200, json={"data": data, "usage": {"total_tokens": 7}})

    assert _reranker(tmp_path, handler).score("q", ["a", "b"]) == [0.2, 0.9]
    assert json.loads((tmp_path / "usage.json").read_text()) == {"rerank-3": 7}


def test_rerank_budget_counts_the_query_once_per_document(tmp_path):
    def handler(request):
        raise AssertionError("must not be sent")

    # 100 query characters x 10 documents is about 500 tokens at worst.
    with pytest.raises(FreeAllowanceError):
        _reranker(tmp_path, handler, token_budget=400).score("q" * 100, ["d"] * 10)
