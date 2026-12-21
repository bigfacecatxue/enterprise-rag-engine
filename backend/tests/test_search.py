from unittest.mock import AsyncMock, MagicMock

import pytest

from rag_engine.models.schemas import ChunkMetadata, SearchResult
from rag_engine.retrieval.search import expand_to_neighbours, hybrid_search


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


def _make_child_result(
    chunk_id: str,
    text: str,
    score: float = 0.9,
    document_id: str = "doc1",
    sequence_index: int = 0,
) -> SearchResult:
    return SearchResult(
        chunk_id=chunk_id,
        text=text,
        score=score,
        metadata=ChunkMetadata(
            document_id=document_id,
            source_file="test.pdf",
            company_name="TestCorp",
            page_number=1,
            chunk_type="child",
            parent_id=None,
            sequence_index=sequence_index,
        ),
    )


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


# --- expand_to_neighbours tests ---


def _make_neighbour_point(point_id: str, text: str, sequence_index: int):
    """Mock Qdrant scroll-result point for a neighbour child chunk."""
    point = MagicMock()
    point.id = point_id
    point.payload = {"text": text, "sequence_index": sequence_index}
    return point


def _scroll_returning(points: list):
    """Configure AsyncMock.scroll to return (points, None) like Qdrant does."""
    return (points, None)


@pytest.mark.asyncio
async def test_expand_to_neighbours_radius_zero_is_noop():
    """radius=0 should return inputs unchanged."""
    client = AsyncMock()
    children = [_make_child_result("c1", "text", sequence_index=5)]
    expanded = await expand_to_neighbours(client, "test_col", children, radius=0)
    assert expanded == children
    client.scroll.assert_not_awaited()


@pytest.mark.asyncio
async def test_expand_to_neighbours_single_child_radius_1():
    """One reranked child with radius=1 fetches itself + adjacent siblings."""
    client = AsyncMock()
    client.scroll.return_value = _scroll_returning([
        _make_neighbour_point("c4", "before", 4),
        _make_neighbour_point("c5", "self",   5),
        _make_neighbour_point("c6", "after",  6),
    ])

    children = [_make_child_result("c5", "self", sequence_index=5)]
    expanded = await expand_to_neighbours(client, "test_col", children, radius=1)

    assert len(expanded) == 1
    assert expanded[0].text == "before\n\nself\n\nafter"
    assert expanded[0].metadata.chunk_type == "parent"


@pytest.mark.asyncio
async def test_expand_to_neighbours_merges_overlapping_ranges_in_same_doc():
    """Two reranked children whose [n-R, n+R] windows overlap merge into
    one block ordered by sequence_index."""
    client = AsyncMock()
    # child c5 (idx=5, range [4..6]) and c6 (idx=6, range [5..7]) overlap → merged [4..7]
    client.scroll.return_value = _scroll_returning([
        _make_neighbour_point("c4", "four",  4),
        _make_neighbour_point("c5", "five",  5),
        _make_neighbour_point("c6", "six",   6),
        _make_neighbour_point("c7", "seven", 7),
    ])

    children = [
        _make_child_result("c5", "five", score=0.95, sequence_index=5),
        _make_child_result("c6", "six",  score=0.80, sequence_index=6),
    ]
    expanded = await expand_to_neighbours(client, "test_col", children, radius=1)

    assert len(expanded) == 1
    assert expanded[0].text == "four\n\nfive\n\nsix\n\nseven"
    assert expanded[0].score == 0.95  # best contributing child
    assert client.scroll.await_count == 1  # one merged range → one query


@pytest.mark.asyncio
async def test_expand_to_neighbours_does_not_merge_across_documents():
    """Children from different docs at the same per-doc sequence_index
    must produce separate blocks."""
    client = AsyncMock()
    # Two scroll calls — one per doc. side_effect cycles per call.
    client.scroll.side_effect = [
        _scroll_returning([_make_neighbour_point("A_c5", "from A", 5)]),
        _scroll_returning([_make_neighbour_point("B_c5", "from B", 5)]),
    ]

    children = [
        _make_child_result("A_c5", "from A", score=0.9,
                           document_id="docA", sequence_index=5),
        _make_child_result("B_c5", "from B", score=0.8,
                           document_id="docB", sequence_index=5),
    ]
    expanded = await expand_to_neighbours(client, "test_col", children, radius=1)

    assert len(expanded) == 2
    assert {r.text for r in expanded} == {"from A", "from B"}


@pytest.mark.asyncio
async def test_expand_to_neighbours_disjoint_ranges_in_same_doc():
    """Two reranked children far apart in the same doc → two separate
    blocks, ranked by score descending."""
    client = AsyncMock()
    client.scroll.side_effect = [
        _scroll_returning([_make_neighbour_point("c10", "early", 10)]),
        _scroll_returning([_make_neighbour_point("c100", "later", 100)]),
    ]

    children = [
        _make_child_result("c10",  "early", score=0.7, sequence_index=10),
        _make_child_result("c100", "later", score=0.9, sequence_index=100),
    ]
    expanded = await expand_to_neighbours(client, "test_col", children, radius=1)

    assert len(expanded) == 2
    assert expanded[0].text == "later"  # higher score first
    assert expanded[1].text == "early"


@pytest.mark.asyncio
async def test_expand_to_neighbours_preserves_no_doc_results():
    """Children without document_id are passed through untouched."""
    client = AsyncMock()
    orphan = SearchResult(
        chunk_id="c1",
        text="orphan",
        score=0.9,
        metadata=ChunkMetadata(
            document_id="",  # no doc → can't fetch neighbours
            source_file="test.pdf",
            chunk_type="child",
        ),
    )
    expanded = await expand_to_neighbours(client, "test_col", [orphan], radius=1)
    assert len(expanded) == 1
    assert expanded[0].text == "orphan"


@pytest.mark.asyncio
async def test_expand_to_neighbours_empty_input():
    client = AsyncMock()
    expanded = await expand_to_neighbours(client, "test_col", [], radius=1)
    assert expanded == []


@pytest.mark.asyncio
async def test_hybrid_search_filters_by_filing_type_and_year():
    client = AsyncMock()
    client.query_points.return_value = MagicMock(points=[])
    vectors = {"dense_vector": [0.1], "sparse_vector": {"indices": [1], "values": [1.0]}}

    await hybrid_search(client, "c", **vectors, filing_type="10-K", fiscal_year=2022)
    await hybrid_search(client, "c", **vectors)

    used = [
        {c.key: c.match.value for c in call.kwargs["prefetch"][0].filter.must}
        for call in client.query_points.call_args_list
    ]
    assert used == [
        {"chunk_type": "child", "filing_type": "10-K", "fiscal_year": 2022},
        {"chunk_type": "child"},
    ]


@pytest.mark.asyncio
async def test_hybrid_search_filters_by_period_end_and_document():
    from datetime import date

    client = AsyncMock()
    client.query_points.return_value = MagicMock(points=[])
    vectors = {"dense_vector": [0.1], "sparse_vector": {"indices": [1], "values": [1.0]}}

    await hybrid_search(
        client, "c", **vectors,
        period_end_from=date(2023, 1, 1), document_ids=["d1", "d2"],
    )

    prefetch = client.query_points.call_args.kwargs["prefetch"][0]
    conditions = {c.key: c for c in prefetch.filter.must}
    assert conditions["period_end"].range.gte == date(2023, 1, 1)
    assert conditions["period_end"].range.lte is None
    assert conditions["document_id"].match.any == ["d1", "d2"]


@pytest.mark.asyncio
async def test_list_filings_reads_first_chunk_of_each_document():
    from rag_engine.retrieval.search import list_filings

    client = AsyncMock()
    client.scroll.return_value = ([MagicMock(payload={
        "document_id": "d1", "source_file": "a.pdf", "company_name": "ACME",
        "filing_type": "10-K", "fiscal_year": 2022, "period_end": "2022-12-31",
    })], None)

    filings = await list_filings(client, "c", "ACME")

    assert [(f.document_id, str(f.period_end)) for f in filings] == [("d1", "2022-12-31")]
    must = {c.key: c.match.value for c in client.scroll.call_args.kwargs["scroll_filter"].must}
    assert must == {"company_name": "ACME", "sequence_index": 0}
