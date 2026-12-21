from datetime import date
from unittest.mock import AsyncMock, MagicMock

import pytest
from qdrant_client import models

from rag_engine.models.schemas import Chunk, ChunkMetadata
from rag_engine.store import ChunkRange, QdrantStore


@pytest.fixture
def qdrant():
    client = AsyncMock()
    client.get_collections.return_value = MagicMock(collections=[])
    client.query_points.return_value = MagicMock(points=[])
    return client


@pytest.fixture
def store(qdrant, mock_embedder):
    return QdrantStore(qdrant, mock_embedder)


def _point(point_id: str, score: float = 0.0, **payload) -> MagicMock:
    return MagicMock(id=point_id, score=score, payload=payload)


def _has_collection(qdrant, dense_dim: int) -> None:
    existing = MagicMock()
    existing.name = "c"
    qdrant.get_collections.return_value = MagicMock(collections=[existing])
    info = MagicMock()
    info.config.params.vectors = {"dense": MagicMock(size=dense_dim)}
    qdrant.get_collection.return_value = info


@pytest.mark.asyncio
async def test_ensure_collection_creates_when_missing(store, qdrant):
    await store.ensure_collection("c", 1024)

    kwargs = qdrant.create_collection.call_args.kwargs
    assert kwargs["collection_name"] == "c"
    assert kwargs["vectors_config"]["dense"].size == 1024


@pytest.mark.asyncio
async def test_ensure_collection_keeps_an_existing_one(store, qdrant):
    _has_collection(qdrant, 1024)
    await store.ensure_collection("c", 1024)
    qdrant.create_collection.assert_not_called()


@pytest.mark.asyncio
async def test_ensure_collection_rejects_another_vector_size(store, qdrant):
    _has_collection(qdrant, 384)
    with pytest.raises(ValueError, match="384-dimension"):
        await store.ensure_collection("c", 1024)


@pytest.mark.asyncio
async def test_upsert_makes_sparse_vectors_from_the_search_text(store, qdrant, mock_embedder):
    chunk = Chunk(
        id="c1", text="| Revenue | $1B |",
        metadata=ChunkMetadata(
            document_id="d1", source_file="a.pdf", period_end=date(2022, 12, 31)
        ),
    )

    await store.upsert("c", [chunk], ["Revenue: $1B"], [[0.1, 0.2]])

    mock_embedder.embed_sparse.assert_called_once_with(["Revenue: $1B"])
    [point] = qdrant.upsert.call_args.kwargs["points"]
    assert point.id == "c1"
    assert point.vector["dense"] == [0.1, 0.2]
    assert point.vector["sparse"].indices == [1, 2, 3]
    assert point.payload["text"] == "| Revenue | $1B |"
    assert point.payload["period_end"] == "2022-12-31"


@pytest.mark.asyncio
async def test_delete_document_selects_by_document_id(store, qdrant):
    await store.delete_document("c", "doc123")

    kwargs = qdrant.delete.call_args.kwargs
    assert kwargs["collection_name"] == "c"
    assert isinstance(kwargs["points_selector"], models.FilterSelector)
    [condition] = kwargs["points_selector"].filter.must
    assert (condition.key, condition.match.value) == ("document_id", "doc123")


@pytest.mark.asyncio
async def test_hybrid_search_returns_results_in_order(store, qdrant, mock_embedder):
    qdrant.query_points.return_value = MagicMock(points=[
        _point("c1", 0.95, text="First", document_id="d1", page_number=4),
        _point("c2", 0.85, text="Second", document_id="d1", page_number=7),
    ])

    results = await store.hybrid_search("c", "revenue", [0.1], top_k=10)

    mock_embedder.embed_query_sparse.assert_called_once_with("revenue")
    assert [(r.chunk_id, r.text, r.score, r.metadata.page_number) for r in results] == [
        ("c1", "First", 0.95, 4), ("c2", "Second", 0.85, 7),
    ]


@pytest.mark.asyncio
async def test_hybrid_search_filters_both_searches(store, qdrant):
    await store.hybrid_search(
        "c", "q", [0.1], company_name="ACME", filing_type="10-K", fiscal_year=2022
    )
    await store.hybrid_search("c", "q", [0.1])

    used = [
        [{c.key: c.match.value for c in prefetch.filter.must}
         for prefetch in call.kwargs["prefetch"]]
        for call in qdrant.query_points.call_args_list
    ]
    every_filter = {
        "chunk_type": "child", "company_name": "ACME", "filing_type": "10-K",
        "fiscal_year": 2022,
    }
    assert used == [[every_filter] * 2, [{"chunk_type": "child"}] * 2]


@pytest.mark.asyncio
async def test_hybrid_search_filters_by_period_end_and_document(store, qdrant):
    await store.hybrid_search(
        "c", "q", [0.1], period_end_from=date(2023, 1, 1), document_ids=["d1", "d2"]
    )

    prefetch = qdrant.query_points.call_args.kwargs["prefetch"][0]
    conditions = {c.key: c for c in prefetch.filter.must}
    assert conditions["period_end"].range.gte == date(2023, 1, 1)
    assert conditions["period_end"].range.lte is None
    assert conditions["document_id"].match.any == ["d1", "d2"]


@pytest.mark.asyncio
async def test_fetch_ranges_sorts_chunks_and_survives_a_failed_lookup(store, qdrant):
    async def scroll(scroll_filter, limit, **_):
        document, span = scroll_filter.must
        if document.match.value == "broken":
            raise RuntimeError("timeout")
        assert (span.range.gte, span.range.lte, limit) == (4, 5, 2)
        return [_point("b", sequence_index=5), _point("a", sequence_index=4)], None

    qdrant.scroll.side_effect = scroll

    fetched = await store.fetch_ranges(
        "c", [ChunkRange("broken", 0, 2), ChunkRange("d1", 4, 5)]
    )

    assert [[r.chunk_id for r in chunks] for chunks in fetched] == [[], ["a", "b"]]


@pytest.mark.asyncio
async def test_list_filings_reads_the_first_chunk_of_each_document(store, qdrant):
    qdrant.scroll.return_value = ([_point(
        "x", document_id="d1", source_file="a.pdf", company_name="ACME",
        filing_type="10-K", fiscal_year=2022, period_end="2022-12-31",
    )], None)

    filings = await store.list_filings("c", "ACME")

    assert [(f.document_id, str(f.period_end)) for f in filings] == [("d1", "2022-12-31")]
    must = {c.key: c.match.value for c in qdrant.scroll.call_args.kwargs["scroll_filter"].must}
    assert must == {"company_name": "ACME", "sequence_index": 0}
