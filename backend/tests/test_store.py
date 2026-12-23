"""VectorStore through the real turbopuffer client, with only the HTTP calls faked."""

import json
from datetime import date

import httpx2
import pytest
from turbopuffer import AsyncTurbopuffer

from rag_engine.models.schemas import Chunk, ChunkMetadata
from rag_engine.store import ChunkRange, VectorStore, create_store

ID_1 = "11111111-1111-1111-1111-111111111111"
ID_2 = "22222222-2222-2222-2222-222222222222"
USAGE = {"billing": {}, "performance": {}}


class FakeServer:
    """Records request bodies; answers with the queued (status, body) replies."""

    def __init__(self) -> None:
        self.replies: list[tuple[int, dict]] = []
        self.requests: list[tuple[str, str, dict]] = []

    def __call__(self, request: httpx2.Request) -> httpx2.Response:
        body = json.loads(request.content) if request.content else {}
        self.requests.append((request.method, request.url.path, body))
        status, reply = self.replies.pop(0)
        return httpx2.Response(status, json=reply)

    @property
    def body(self) -> dict:
        return self.requests[-1][2]


@pytest.fixture
def server():
    return FakeServer()


@pytest.fixture
def store(server):
    http = httpx2.AsyncClient(transport=httpx2.MockTransport(server))
    return VectorStore(AsyncTurbopuffer(
        api_key="test", region="aws-ca-central-1", http_client=http, max_retries=0
    ))


def _found(*rows: dict) -> tuple[int, dict]:
    return 200, {"results": [{"rows": list(rows)}], **USAGE}


def _conditions(query: dict) -> list:
    operator, conditions = query["filters"]
    assert operator == "And"
    return conditions


WROTE = (200, {"status": "OK", "message": "", "rows_affected": 1, "billing": {}})


@pytest.mark.asyncio
async def test_ensure_collection_creates_a_missing_namespace(store, server):
    server.replies = [(404, {"status": "error", "error": "namespace not found"}), WROTE]

    await store.ensure_collection("filings", 1024)

    _, path, body = server.requests[-1]
    assert path.endswith("/namespaces/filings")
    assert body["create_namespace"] is True
    assert body["distance_metric"] == "cosine_distance"
    assert body["schema"]["vector"] == {"type": "[1024]f32", "ann": True}
    search = body["schema"]["search_text"]["full_text_search"]
    assert (search["stemming"], search["remove_stopwords"]) == (True, True)


@pytest.mark.asyncio
async def test_ensure_collection_checks_the_vector_size(store, server):
    metadata = {"schema": {"vector": {"type": "[384]f32", "ann": True}}}
    server.replies = [(200, metadata), (200, metadata)]

    await store.ensure_collection("c", 384)
    with pytest.raises(ValueError, match=r"holds \[384\]f32 vectors"):
        await store.ensure_collection("c", 1024)

    assert [method for method, _, _ in server.requests] == ["GET", "GET"]  # nothing written


@pytest.mark.asyncio
async def test_upsert_sends_the_chunk_and_its_search_words(store, server):
    server.replies = [WROTE]
    chunk = Chunk(
        id=ID_1, text="| Revenue | $1,560 |",
        metadata=ChunkMetadata(
            document_id="d1", source_file="a.pdf", period_end=date(2022, 12, 31), page_number=4
        ),
    )

    await store.upsert("c", [chunk], ["Revenue: $1,560"], [[0.5, 0.25]])

    [row] = server.body["upsert_rows"]
    assert row["id"] == ID_1
    assert row["text"] == "| Revenue | $1,560 |"
    assert row["search_text"] == "Revenue 1 560"
    assert row["period_end"] == "2022-12-31"
    assert row["page_number"] == 4


@pytest.mark.asyncio
async def test_delete_document_filters_by_document_id(store, server):
    server.replies = [WROTE]
    await store.delete_document("c", "doc123")
    assert server.body == {"delete_by_filter": ["document_id", "Eq", "doc123"]}


@pytest.mark.asyncio
async def test_hybrid_search_fuses_vector_and_keyword_search(store, server):
    server.replies = [_found(
        {"id": ID_1, "$dist": 0.03, "text": "First", "document_id": "d1", "page_number": 4,
         "period_end": "2022-12-31", "fiscal_year": None},
        {"id": ID_2, "$dist": 0.02, "text": "Second", "document_id": "d1", "page_number": 7},
    )]

    results = await store.hybrid_search("c", "Was revenue $1,560?", [0.5, 0.25], top_k=30)

    body = server.body
    dense, keyword = body["queries"]
    assert dense["rank_by"][:2] == ["vector", "ANN"]
    assert keyword["rank_by"] == ["search_text", "BM25", "Was revenue 1 560"]
    assert (dense["limit"], keyword["limit"], body["limit"]) == (30, 30, 30)
    assert body["rerank_by"] == ["RRF", {"rank_constant": 60, "weights": [1.0, 1.0]}]
    assert "search_text" not in dense["include_attributes"]
    assert [(r.chunk_id, r.text, r.score, r.metadata.page_number) for r in results] == [
        (ID_1, "First", 0.03, 4), (ID_2, "Second", 0.02, 7),
    ]
    assert results[0].metadata.period_end == date(2022, 12, 31)


@pytest.mark.asyncio
async def test_hybrid_search_never_sends_an_empty_keyword_search(store, server):
    """turbopuffer answers 400 to one; a stop word matches nothing instead."""
    server.replies = [_found()]

    await store.hybrid_search("c", "???", [0.5, 0.25])

    assert server.body["queries"][1]["rank_by"] == ["search_text", "BM25", "the"]


@pytest.mark.asyncio
async def test_hybrid_search_applies_every_filter_to_both_searches(store, server):
    server.replies = [_found(), _found()]

    await store.hybrid_search(
        "c", "q", [0.5], company_name="ACME", filing_type="10-K", fiscal_year=2022,
        period_end_from=date(2022, 1, 1), period_end_to=date(2022, 12, 31),
        document_ids=["d1", "d2"],
    )
    filters = [_conditions(q) for q in server.body["queries"]]
    assert filters == [[
        ["chunk_type", "Eq", "child"],
        ["company_name", "Eq", "ACME"],
        ["filing_type", "Eq", "10-K"],
        ["fiscal_year", "Eq", 2022],
        ["period_end", "Gte", "2022-01-01"],
        ["period_end", "NotEq", None],  # "Lte" would let undated chunks through
        ["period_end", "Lte", "2022-12-31"],
        ["document_id", "In", ["d1", "d2"]],
    ]] * 2

    await store.hybrid_search("c", "q", [0.5])
    assert _conditions(server.body["queries"][0]) == [["chunk_type", "Eq", "child"]]


@pytest.mark.asyncio
async def test_fetch_ranges_sends_at_most_16_lookups_per_request(store, server):
    def reply(count: int) -> tuple[int, dict]:
        row = {"id": ID_1, "text": "t", "document_id": "d", "sequence_index": 3}
        return 200, {"results": [{"rows": [row]}] * count, **USAGE}

    server.replies = [reply(16), reply(4)]

    fetched = await store.fetch_ranges("c", [ChunkRange(f"d{i}", 3, 7) for i in range(20)])

    assert [len(chunks) for chunks in fetched] == [1] * 20
    assert [len(body["queries"]) for _, _, body in server.requests] == [16, 4]
    query = server.requests[0][2]["queries"][0]
    assert query["rank_by"] == ["sequence_index", "asc"]
    assert query["limit"] == 5
    assert _conditions(query) == [
        ["document_id", "Eq", "d0"], ["sequence_index", "Gte", 3], ["sequence_index", "Lte", 7],
    ]


@pytest.mark.asyncio
async def test_fetch_ranges_survives_a_failed_request(store, server):
    server.replies = [(500, {"status": "error", "error": "down"})]
    assert await store.fetch_ranges("c", [ChunkRange("a", 0, 2), ChunkRange("b", 0, 2)]) == [
        [], [],
    ]


@pytest.mark.asyncio
async def test_list_filings_reads_the_first_chunk_of_each_document(store, server):
    server.replies = [(200, {"rows": [{
        "id": ID_1, "document_id": "d1", "source_file": "a.pdf", "company_name": "ACME",
        "filing_type": "10-K", "fiscal_year": 2022, "period_end": "2022-12-31",
    }], **USAGE})]

    filings = await store.list_filings("c", "ACME")

    assert [(f.document_id, str(f.period_end)) for f in filings] == [("d1", "2022-12-31")]
    assert _conditions(server.body) == [
        ["company_name", "Eq", "ACME"], ["sequence_index", "Eq", 0],
    ]


@pytest.mark.asyncio
async def test_check_raises_when_the_key_is_rejected(store, server):
    server.replies = [(200, {"namespaces": []}), (401, {"status": "error", "error": "bad key"})]
    await store.check()
    with pytest.raises(Exception, match="bad key"):
        await store.check()


@pytest.mark.asyncio
async def test_delete_collection_ignores_a_missing_one(store, server):
    server.replies = [(200, {"schema": {}}), (200, {"status": "OK"})]
    await store.delete_collection("c")
    assert [method for method, _, _ in server.requests] == ["GET", "DELETE"]

    server.requests.clear()
    server.replies = [(404, {"status": "error", "error": "namespace not found"})]
    await store.delete_collection("c")
    assert [method for method, _, _ in server.requests] == ["GET"]


def test_create_store_needs_a_key(monkeypatch):
    with pytest.raises(ValueError, match="TURBOPUFFER_API_KEY is not set"):
        create_store()
    monkeypatch.setattr("rag_engine.config.settings.turbopuffer_api_key", "test")
    assert isinstance(create_store(), VectorStore)
