from unittest.mock import AsyncMock, MagicMock

import pytest

from rag_engine.retrieval.search import hybrid_search


def _make_point(point_id, text, score=0.9, company="TestCorp"):
    point = MagicMock()
    point.id = point_id
    point.score = score
    point.payload = {
        "text": text,
        "document_id": "doc123",
        "source_file": "test.pdf",
        "company_name": company,
        "page_number": 1,
        "chunk_type": "child",
        "parent_id": "doc123_p_001",
    }
    return point


@pytest.mark.asyncio
async def test_hybrid_search_returns_results():
    """Should return SearchResult objects from Qdrant query."""
    client = AsyncMock()
    client.query_points.return_value = MagicMock(
        points=[
            _make_point("c1", "First result", 0.95),
            _make_point("c2", "Second result", 0.85),
        ]
    )

    results = await hybrid_search(
        client=client,
        collection_name="test_collection",
        dense_vector=[0.1] * 384,
        sparse_vector={"indices": [1, 2], "values": [0.5, 0.3]},
        top_k=10,
    )

    assert len(results) == 2
    assert results[0].chunk_id == "c1"
    assert results[0].text == "First result"
    assert results[0].score == 0.95


@pytest.mark.asyncio
async def test_hybrid_search_with_company_filter():
    """Should pass company_name filter to Qdrant."""
    client = AsyncMock()
    client.query_points.return_value = MagicMock(points=[])

    await hybrid_search(
        client=client,
        collection_name="test_collection",
        dense_vector=[0.1] * 384,
        sparse_vector={"indices": [1], "values": [0.5]},
        company_name="ACME",
    )

    call_kwargs = client.query_points.call_args.kwargs
    query_filter = call_kwargs["prefetch"][0].filter
    # Should have 2 conditions: chunk_type=child AND company_name=ACME
    assert len(query_filter.must) == 2


@pytest.mark.asyncio
async def test_hybrid_search_empty_results():
    """Should handle empty results gracefully."""
    client = AsyncMock()
    client.query_points.return_value = MagicMock(points=[])

    results = await hybrid_search(
        client=client,
        collection_name="test_collection",
        dense_vector=[0.1] * 384,
        sparse_vector={"indices": [], "values": []},
    )

    assert results == []
