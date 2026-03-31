"""Tests for streaming SSE responses."""

import json
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from rag_engine.llm.generator import AnswerGenerator
from rag_engine.models.schemas import ChunkMetadata, SearchResult
from rag_engine.retrieval.engine import retrieve_stream


def _make_result(chunk_id: str, text: str) -> SearchResult:
    return SearchResult(
        chunk_id=chunk_id,
        text=text,
        score=0.9,
        metadata=ChunkMetadata(
            document_id="doc1",
            source_file="10k.pdf",
            page_number=42,
            company_name="ACME",
        ),
    )


# --- generate_stream tests ---


@pytest.mark.asyncio
@patch("rag_engine.llm.generator.settings")
async def test_generate_stream_no_api_key_yields_fallback(mock_settings):
    """Without API key, should yield a single fallback chunk."""
    mock_settings.anthropic_api_key = ""
    gen = AnswerGenerator(api_key="")
    sources = [_make_result("c1", "Revenue was $1B.")]
    chunks = [c async for c in gen.generate_stream("What was revenue?", sources)]
    assert chunks == ["Revenue was $1B."]


@pytest.mark.asyncio
async def test_generate_stream_yields_chunks():
    """With a mocked streaming client, should yield text deltas."""
    mock_stream_ctx = MagicMock()
    mock_stream_ctx.__enter__ = MagicMock(return_value=mock_stream_ctx)
    mock_stream_ctx.__exit__ = MagicMock(return_value=False)
    mock_stream_ctx.text_stream = iter(["Hello", " world", "!"])

    mock_client = MagicMock()
    mock_client.messages.stream.return_value = mock_stream_ctx

    gen = AnswerGenerator(client=mock_client, api_key="sk-test")
    sources = [_make_result("c1", "Revenue was $1B.")]
    chunks = [c async for c in gen.generate_stream("Q?", sources)]
    assert chunks == ["Hello", " world", "!"]


@pytest.mark.asyncio
async def test_generate_stream_api_error_yields_fallback():
    """On streaming API error, should yield fallback chunk."""
    mock_client = MagicMock()
    mock_client.messages.stream.side_effect = RuntimeError("API down")

    gen = AnswerGenerator(client=mock_client, api_key="sk-test")
    sources = [_make_result("c1", "Revenue was $1B.")]
    chunks = [c async for c in gen.generate_stream("Q?", sources)]
    assert chunks == ["Revenue was $1B."]


# --- retrieve_stream tests ---


@pytest.mark.asyncio
@patch("rag_engine.retrieval.engine.hybrid_search", new_callable=AsyncMock)
async def test_retrieve_stream_yields_sources_then_chunks_then_done(mock_search):
    """retrieve_stream should yield sources event, answer chunks, then done."""
    mock_search.return_value = [
        _make_result("c1", "Revenue was $1B."),
    ]

    mock_embedder = MagicMock()
    mock_embedder.embed_query.return_value = [0.1] * 384
    mock_embedder.embed_query_sparse.return_value = {"indices": [1], "values": [0.5]}

    mock_reranker = MagicMock()
    mock_reranker.rerank.return_value = [_make_result("c1", "Revenue was $1B.")]

    # Generator that yields two chunks
    mock_generator = MagicMock(spec=AnswerGenerator)

    async def _fake_stream(query, sources):
        yield "Hello"
        yield " world"

    mock_generator.generate_stream = _fake_stream

    mock_expander = MagicMock()
    mock_expander.expand.side_effect = lambda q: q

    client = AsyncMock()

    events = []
    async for event in retrieve_stream(
        client=client,
        query="What was revenue?",
        embedder=mock_embedder,
        reranker=mock_reranker,
        generator=mock_generator,
        expander=mock_expander,
    ):
        events.append(event)

    assert events[0].type == "sources"
    assert len(events[0].sources) == 1
    assert events[1].type == "answer_chunk"
    assert events[1].text == "Hello"
    assert events[2].type == "answer_chunk"
    assert events[2].text == " world"
    assert events[3].type == "done"


@pytest.mark.asyncio
@patch("rag_engine.retrieval.engine.hybrid_search", new_callable=AsyncMock)
async def test_retrieve_stream_error_yields_error_event(mock_search):
    """On exception, retrieve_stream should yield an error event."""
    mock_search.side_effect = RuntimeError("Search failed")

    mock_embedder = MagicMock()
    mock_embedder.embed_query.return_value = [0.1] * 384
    mock_embedder.embed_query_sparse.return_value = {"indices": [1], "values": [0.5]}

    mock_expander = MagicMock()
    mock_expander.expand.side_effect = lambda q: q

    client = AsyncMock()

    events = []
    async for event in retrieve_stream(
        client=client,
        query="Q?",
        embedder=mock_embedder,
        expander=mock_expander,
    ):
        events.append(event)

    assert len(events) == 1
    assert events[0].type == "error"
    assert "Search failed" in events[0].message


# --- Route integration tests ---


@patch("rag_engine.retrieval.engine.hybrid_search", new_callable=AsyncMock)
def test_stream_route_returns_sse(mock_search, client):
    """POST /query/stream should return text/event-stream content type."""
    mock_search.return_value = [_make_result("c1", "Revenue was $1B.")]

    mock_embedder = MagicMock()
    mock_embedder.embed_query.return_value = [0.1] * 384
    mock_embedder.embed_query_sparse.return_value = {"indices": [1], "values": [0.5]}

    mock_reranker = MagicMock()
    mock_reranker.rerank.return_value = [_make_result("c1", "Revenue was $1B.")]

    app = client.app
    app.state.embedder = mock_embedder
    app.state.reranker = mock_reranker

    response = client.post("/query/stream", json={"query": "What was revenue?"})
    assert response.status_code == 200
    assert "text/event-stream" in response.headers["content-type"]


@patch("rag_engine.retrieval.engine.hybrid_search", new_callable=AsyncMock)
def test_stream_route_event_format(mock_search, client):
    """Each SSE line should follow 'data: {json}' format."""
    mock_search.return_value = [_make_result("c1", "Revenue was $1B.")]

    mock_embedder = MagicMock()
    mock_embedder.embed_query.return_value = [0.1] * 384
    mock_embedder.embed_query_sparse.return_value = {"indices": [1], "values": [0.5]}

    mock_reranker = MagicMock()
    mock_reranker.rerank.return_value = [_make_result("c1", "Revenue was $1B.")]

    app = client.app
    app.state.embedder = mock_embedder
    app.state.reranker = mock_reranker

    response = client.post("/query/stream", json={"query": "What was revenue?"})
    lines = [line for line in response.text.split("\n") if line.startswith("data:")]

    assert len(lines) >= 3  # sources + at least one chunk + done

    # First event should be sources
    first_event = json.loads(lines[0].removeprefix("data: "))
    assert first_event["type"] == "sources"

    # Last event should be done
    last_event = json.loads(lines[-1].removeprefix("data: "))
    assert last_event["type"] == "done"
