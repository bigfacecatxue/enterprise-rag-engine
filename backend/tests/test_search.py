from unittest.mock import AsyncMock, MagicMock

import pytest

from rag_engine.models.schemas import ChunkMetadata, SearchResult
from rag_engine.retrieval.search import expand_to_parents, hybrid_search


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
    chunk_id: str, text: str, score: float = 0.9, parent_id: str = "p1"
) -> SearchResult:
    return SearchResult(
        chunk_id=chunk_id,
        text=text,
        score=score,
        metadata=ChunkMetadata(
            document_id="doc1",
            source_file="test.pdf",
            company_name="TestCorp",
            page_number=1,
            chunk_type="child",
            parent_id=parent_id,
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


# --- expand_to_parents tests ---


def _make_parent_point(
    point_id: str,
    child_ids: list[str],
    start_index: int,
    document_id: str = "doc1",
):
    """Mock Qdrant point for a sliding-window parent (payload-only)."""
    point = MagicMock()
    point.id = point_id
    point.payload = {
        "child_ids": child_ids,
        "start_index": start_index,
        "document_id": document_id,
    }
    return point


def _make_child_payload_point(point_id: str, text: str):
    """Mock Qdrant point for a child chunk (used when a merged window
    references children not in the input results)."""
    point = MagicMock()
    point.id = point_id
    point.payload = {"text": text}
    return point


@pytest.mark.asyncio
async def test_expand_to_parents_single_child_window():
    """A single child whose parent window is just itself should round-trip its text."""
    client = AsyncMock()
    client.retrieve.return_value = [
        _make_parent_point("p1", child_ids=["c1"], start_index=5),
    ]

    children = [_make_child_result("c1", "child text", parent_id="p1")]
    expanded = await expand_to_parents(client, "test_col", children)

    assert len(expanded) == 1
    assert expanded[0].text == "child text"
    assert expanded[0].metadata.chunk_type == "parent"


@pytest.mark.asyncio
async def test_expand_to_parents_merges_overlapping_windows():
    """Two children with overlapping parent windows should produce one
    merged block containing the union of their child text."""
    client = AsyncMock()
    parent_points = [
        # p_for_c2: window covers [c1, c2, c3] starting at index 1
        _make_parent_point("p2", child_ids=["c1", "c2", "c3"], start_index=1),
        # p_for_c3: window covers [c2, c3, c4] starting at index 2 — overlaps p2
        _make_parent_point("p3", child_ids=["c2", "c3", "c4"], start_index=2),
    ]
    extra_child_points = [
        _make_child_payload_point("c1", "first"),
        _make_child_payload_point("c4", "fourth"),
    ]
    client.retrieve.side_effect = [parent_points, extra_child_points]

    children = [
        _make_child_result("c2", "second", score=0.95, parent_id="p2"),
        _make_child_result("c3", "third", score=0.80, parent_id="p3"),
    ]
    expanded = await expand_to_parents(client, "test_col", children)

    assert len(expanded) == 1
    assert expanded[0].text == "first\n\nsecond\n\nthird\n\nfourth"
    # Ranked by best contributing child score (c2 at 0.95)
    assert expanded[0].score == 0.95


@pytest.mark.asyncio
async def test_expand_to_parents_does_not_merge_across_documents():
    """Windows from different documents must not merge even if their per-doc
    child indices overlap (each document numbers its children from 0)."""
    client = AsyncMock()
    client.retrieve.return_value = [
        _make_parent_point("pA", child_ids=["A_c5"], start_index=5, document_id="docA"),
        _make_parent_point("pB", child_ids=["B_c5"], start_index=5, document_id="docB"),
    ]

    children = [
        SearchResult(
            chunk_id="A_c5",
            text="from doc A",
            score=0.9,
            metadata=ChunkMetadata(
                document_id="docA", source_file="A.pdf",
                chunk_type="child", parent_id="pA",
            ),
        ),
        SearchResult(
            chunk_id="B_c5",
            text="from doc B",
            score=0.8,
            metadata=ChunkMetadata(
                document_id="docB", source_file="B.pdf",
                chunk_type="child", parent_id="pB",
            ),
        ),
    ]
    expanded = await expand_to_parents(client, "test_col", children)

    assert len(expanded) == 2
    texts = {r.text for r in expanded}
    assert texts == {"from doc A", "from doc B"}


@pytest.mark.asyncio
async def test_expand_to_parents_disjoint_windows():
    """Two children with non-overlapping parent windows yield two results,
    ranked by score descending."""
    client = AsyncMock()
    client.retrieve.return_value = [
        _make_parent_point("p_low", child_ids=["c10"], start_index=10),
        _make_parent_point("p_high", child_ids=["c100"], start_index=100),
    ]

    children = [
        _make_child_result("c10", "early text", score=0.7, parent_id="p_low"),
        _make_child_result("c100", "later text", score=0.9, parent_id="p_high"),
    ]
    expanded = await expand_to_parents(client, "test_col", children)

    assert len(expanded) == 2
    # Sorted by score desc — later text (0.9) should come first
    assert expanded[0].text == "later text"
    assert expanded[1].text == "early text"


@pytest.mark.asyncio
async def test_expand_to_parents_preserves_no_parent_results():
    """Children without parent_id should be kept as-is."""
    client = AsyncMock()
    client.retrieve.return_value = []

    child_no_parent = SearchResult(
        chunk_id="c1",
        text="orphan child",
        score=0.9,
        metadata=ChunkMetadata(
            document_id="doc1",
            source_file="test.pdf",
            chunk_type="child",
            parent_id=None,
        ),
    )
    expanded = await expand_to_parents(client, "test_col", [child_no_parent])

    assert len(expanded) == 1
    assert expanded[0].text == "orphan child"


@pytest.mark.asyncio
async def test_expand_to_parents_empty_input():
    """Empty input should return empty output."""
    client = AsyncMock()
    expanded = await expand_to_parents(client, "test_col", [])
    assert expanded == []
