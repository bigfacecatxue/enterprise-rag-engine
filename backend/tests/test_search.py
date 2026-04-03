from unittest.mock import AsyncMock, MagicMock

import pytest

from rag_engine.models.schemas import ChunkMetadata, SearchResult
from rag_engine.retrieval.search import expand_to_parents, hybrid_search, merge_search_results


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


def _make_parent_point(point_id: str, text: str):
    """Create a mock Qdrant point for parent chunk retrieval."""
    point = MagicMock()
    point.id = point_id
    point.payload = {"text": text}
    return point


@pytest.mark.asyncio
async def test_expand_to_parents_replaces_child_text():
    """Child text should be replaced with parent text."""
    client = AsyncMock()
    client.retrieve.return_value = [
        _make_parent_point("p1", "Full parent text with much more context."),
    ]

    children = [_make_child_result("c1", "short child text", parent_id="p1")]
    expanded = await expand_to_parents(client, "test_col", children)

    assert len(expanded) == 1
    assert expanded[0].text == "Full parent text with much more context."
    assert expanded[0].metadata.chunk_type == "parent"


@pytest.mark.asyncio
async def test_expand_to_parents_deduplicates_siblings():
    """Multiple children sharing a parent should produce one result."""
    client = AsyncMock()
    client.retrieve.return_value = [
        _make_parent_point("p1", "Parent text."),
    ]

    children = [
        _make_child_result("c1", "child 1", score=0.95, parent_id="p1"),
        _make_child_result("c2", "child 2", score=0.80, parent_id="p1"),
    ]
    expanded = await expand_to_parents(client, "test_col", children)

    assert len(expanded) == 1
    assert expanded[0].chunk_id == "c1"  # highest scored child kept
    assert expanded[0].text == "Parent text."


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


@pytest.mark.asyncio
async def test_expand_to_parents_multiple_parents():
    """Children from different parents should each get their parent text."""
    client = AsyncMock()
    client.retrieve.return_value = [
        _make_parent_point("p1", "Parent 1 text."),
        _make_parent_point("p2", "Parent 2 text."),
    ]

    children = [
        _make_child_result("c1", "child from p1", score=0.9, parent_id="p1"),
        _make_child_result("c2", "child from p2", score=0.8, parent_id="p2"),
    ]
    expanded = await expand_to_parents(client, "test_col", children)

    assert len(expanded) == 2
    assert expanded[0].text == "Parent 1 text."
    assert expanded[1].text == "Parent 2 text."


# --- merge_search_results tests ---


def test_merge_deduplicates_by_chunk_id():
    """Duplicate chunk_ids should keep the higher score."""
    a = [_make_child_result("c1", "text A", score=0.8, parent_id="p1")]
    b = [_make_child_result("c1", "text B", score=0.9, parent_id="p1")]

    merged = merge_search_results(a, b)

    assert len(merged) == 1
    assert merged[0].score == 0.9
    assert merged[0].text == "text B"


def test_merge_combines_unique_chunks():
    """Chunks with different ids should all appear in output."""
    a = [_make_child_result("c1", "text 1", score=0.9, parent_id="p1")]
    b = [_make_child_result("c2", "text 2", score=0.8, parent_id="p2")]

    merged = merge_search_results(a, b)

    assert len(merged) == 2
    assert merged[0].chunk_id == "c1"
    assert merged[1].chunk_id == "c2"


def test_merge_sorted_by_score_descending():
    """Merged results should be sorted by score descending."""
    a = [_make_child_result("c1", "low", score=0.5, parent_id="p1")]
    b = [
        _make_child_result("c2", "high", score=0.95, parent_id="p2"),
        _make_child_result("c3", "mid", score=0.7, parent_id="p3"),
    ]

    merged = merge_search_results(a, b)

    scores = [r.score for r in merged]
    assert scores == [0.95, 0.7, 0.5]


def test_merge_empty_lists():
    """Merging empty lists should return empty."""
    assert merge_search_results([], []) == []


def test_merge_single_list():
    """Merging one populated list with empty should return that list."""
    a = [_make_child_result("c1", "text", score=0.9, parent_id="p1")]

    merged = merge_search_results(a, [])

    assert len(merged) == 1
    assert merged[0].chunk_id == "c1"
