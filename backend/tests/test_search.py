import pytest

from rag_engine.models.schemas import ChunkMetadata, SearchResult
from rag_engine.retrieval.search import expand_to_neighbours
from rag_engine.store import ChunkRange


def _chunk(
    text: str, index: int, score: float = 0.0, document_id: str = "doc1", page: int = 1
) -> SearchResult:
    return SearchResult(
        chunk_id=f"{document_id}_{index}",
        text=text,
        score=score,
        metadata=ChunkMetadata(
            document_id=document_id,
            source_file="test.pdf",
            company_name="TestCorp",
            page_number=page,
            sequence_index=index,
        ),
    )


def _holds(store, chunks: list[SearchResult]) -> None:
    """Make the store serve ranges out of `chunks`."""
    store.fetch_ranges.side_effect = lambda collection, ranges: [
        [
            c for c in chunks
            if c.metadata.document_id == r.document_id
            and r.first <= c.metadata.sequence_index <= r.last
        ]
        for r in ranges
    ]


def _asked_for(store) -> list[ChunkRange]:
    store.fetch_ranges.assert_awaited_once()  # all ranges in one request
    return store.fetch_ranges.call_args.args[1]


@pytest.mark.asyncio
async def test_radius_zero_is_a_noop(mock_store):
    children = [_chunk("text", 5)]
    assert await expand_to_neighbours(mock_store, "c", children, radius=0) == children
    mock_store.fetch_ranges.assert_not_awaited()


@pytest.mark.asyncio
async def test_empty_input(mock_store):
    assert await expand_to_neighbours(mock_store, "c", [], radius=1) == []


@pytest.mark.asyncio
async def test_child_gets_the_chunks_around_it(mock_store):
    _holds(mock_store, [
        _chunk("before", 4, page=8), _chunk("self", 5, page=9), _chunk("after", 6, page=9),
    ])

    [expanded] = await expand_to_neighbours(
        mock_store, "c", [_chunk("self", 5, page=9)], radius=1
    )

    assert expanded.text == "before\n\nself\n\nafter"
    assert expanded.metadata.chunk_type == "parent"
    assert expanded.metadata.page_numbers == [8, 9]


@pytest.mark.asyncio
async def test_range_never_starts_below_zero(mock_store):
    await expand_to_neighbours(mock_store, "c", [_chunk("first", 0)], radius=2)
    assert _asked_for(mock_store) == [ChunkRange("doc1", 0, 2)]


@pytest.mark.asyncio
async def test_touching_ranges_in_a_document_merge(mock_store):
    _holds(mock_store, [_chunk(str(i), i) for i in range(20)])
    children = [_chunk("9", 9, 0.5), _chunk("5", 5, 0.95), _chunk("6", 6, 0.8)]

    [expanded] = await expand_to_neighbours(mock_store, "c", children, radius=1)

    # [4..6] and [5..7] overlap; [8..10] starts right after.
    assert _asked_for(mock_store) == [ChunkRange("doc1", 4, 10)]
    assert expanded.text.split() == ["4", "5", "6", "7", "8", "9", "10"]
    assert expanded.score == 0.95  # best contributing child


@pytest.mark.asyncio
async def test_documents_never_merge(mock_store):
    children = [_chunk("from A", 5, 0.9, "docA"), _chunk("from B", 5, 0.8, "docB")]
    _holds(mock_store, children)

    expanded = await expand_to_neighbours(mock_store, "c", children, radius=1)

    assert [r.text for r in expanded] == ["from A", "from B"]


@pytest.mark.asyncio
async def test_distant_ranges_stay_apart_and_sort_by_score(mock_store):
    children = [_chunk("early", 10, 0.7), _chunk("later", 100, 0.9)]
    _holds(mock_store, children)

    expanded = await expand_to_neighbours(mock_store, "c", children, radius=1)

    assert [r.text for r in expanded] == ["later", "early"]


@pytest.mark.asyncio
async def test_failed_lookup_keeps_the_found_chunks(mock_store):
    children = [_chunk("a", 5, 0.9), _chunk("b", 6, 0.8)]  # mock_store returns no chunks
    assert await expand_to_neighbours(mock_store, "c", children, radius=1) == children


@pytest.mark.asyncio
async def test_chunk_without_document_passes_through(mock_store):
    orphan = _chunk("orphan", 0, document_id="")
    assert await expand_to_neighbours(mock_store, "c", [orphan], radius=1) == [orphan]
