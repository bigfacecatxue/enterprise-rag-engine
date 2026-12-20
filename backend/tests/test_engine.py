"""Tests for retrieval engine with LLM answer generation."""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from rag_engine.models.schemas import ChunkMetadata, SearchResult
from rag_engine.retrieval.engine import rank_chunks, retrieve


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


@pytest.mark.asyncio
@patch("rag_engine.retrieval.engine.expand_to_neighbours", new_callable=AsyncMock)
@patch("rag_engine.retrieval.engine.hybrid_search", new_callable=AsyncMock)
async def test_retrieve_uses_generator(mock_search, mock_expand):
    """Generator should be called with query and reranked sources."""
    mock_search.return_value = [
        _make_result("c1", "Revenue was $1B."),
        _make_result("c2", "Net income was $200M."),
    ]

    reranked = [_make_result("c1", "Revenue was $1B.")]
    mock_expand.return_value = reranked

    mock_embedder = MagicMock()
    mock_embedder.embed_query.return_value = [0.1] * 384
    mock_embedder.embed_query_sparse.return_value = {"indices": [1], "values": [0.5]}

    mock_reranker = MagicMock()
    mock_reranker.rerank.return_value = reranked

    mock_generator = AsyncMock()
    mock_generator.generate.return_value = "ACME's revenue was $1B for FY2024 [1]."

    mock_expander = MagicMock()
    mock_expander.expand.side_effect = lambda q: q

    client = AsyncMock()

    response = await retrieve(
        client=client,
        query="What was revenue?",
        embedder=mock_embedder,
        reranker=mock_reranker,
        generator=mock_generator,
        expander=mock_expander,
    )

    assert response.answer == "ACME's revenue was $1B for FY2024 [1]."
    mock_generator.generate.assert_called_once()


@pytest.mark.asyncio
@patch("rag_engine.retrieval.engine.expand_to_neighbours", new_callable=AsyncMock)
@patch("rag_engine.retrieval.engine.hybrid_search", new_callable=AsyncMock)
async def test_retrieve_generator_fallback_on_no_results(mock_search, mock_expand):
    """With no search results, generator should still be called and return fallback."""
    mock_search.return_value = []
    mock_expand.return_value = []

    mock_embedder = MagicMock()
    mock_embedder.embed_query.return_value = [0.1] * 384
    mock_embedder.embed_query_sparse.return_value = {"indices": [1], "values": [0.5]}

    mock_reranker = MagicMock()
    mock_reranker.rerank.return_value = []

    mock_generator = AsyncMock()
    mock_generator.generate.return_value = "No results found."

    mock_expander = MagicMock()
    mock_expander.expand.side_effect = lambda q: q

    client = AsyncMock()

    response = await retrieve(
        client=client,
        query="Unknown?",
        embedder=mock_embedder,
        reranker=mock_reranker,
        generator=mock_generator,
        expander=mock_expander,
    )

    assert response.answer == "No results found."
    assert response.sources == []
    mock_generator.generate.assert_called_once_with(query="Unknown?", sources=[])


@pytest.mark.asyncio
@pytest.mark.parametrize("enabled", [False, True])
@patch("rag_engine.retrieval.engine.Reranker")
@patch("rag_engine.retrieval.engine.hybrid_search", new_callable=AsyncMock)
async def test_reranker_runs_only_when_enabled(
    mock_search, mock_reranker_cls, enabled, mock_embedder, mock_expander, monkeypatch
):
    monkeypatch.setattr("rag_engine.retrieval.engine.settings.rerank_enabled", enabled)
    hits = [_make_result(f"c{i}", "t") for i in range(8)]
    mock_search.return_value = hits
    mock_reranker_cls.return_value.rerank.return_value = hits[::-1][:5]

    ranked = await rank_chunks(
        AsyncMock(), "Q?", embedder=mock_embedder, expander=mock_expander
    )

    assert mock_reranker_cls.called is enabled
    assert ranked == (hits[::-1][:5] if enabled else hits[:5])
