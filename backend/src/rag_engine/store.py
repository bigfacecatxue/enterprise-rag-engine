"""Vector store: every database call the engine makes goes through here."""

from __future__ import annotations

import asyncio
import logging
import re
from collections.abc import Collection, Mapping, Sequence
from datetime import date
from typing import Any, NamedTuple, Protocol

from qdrant_client import AsyncQdrantClient, models
from turbopuffer import AsyncTurbopuffer, NotFoundError

from rag_engine.config import settings
from rag_engine.ingestion.embedder import Embedder
from rag_engine.models.schemas import Chunk, ChunkMetadata, SearchResult

logger = logging.getLogger(__name__)


class ChunkRange(NamedTuple):
    """Chunks `first` to `last` (inclusive) of one document."""

    document_id: str
    first: int
    last: int


class VectorStore(Protocol):
    async def check(self) -> None:
        """Raise if the database can't be reached."""

    async def close(self) -> None: ...

    async def ensure_collection(self, collection: str, dense_dim: int) -> None:
        """Create the collection if needed.

        Raises ValueError if it was built for another vector size.
        """

    async def upsert(
        self,
        collection: str,
        chunks: Sequence[Chunk],
        search_texts: Sequence[str],
        dense_vectors: Sequence[list[float]],
    ) -> None:
        """Store chunks. `search_texts` is what keyword search sees of each one."""

    async def delete_document(self, collection: str, document_id: str) -> None:
        """Delete every chunk of a document."""

    async def hybrid_search(
        self,
        collection: str,
        query_text: str,
        dense_vector: list[float],
        top_k: int = 50,
        company_name: str = "",
        filing_type: str = "",
        fiscal_year: int = 0,
        period_end_from: date | None = None,
        period_end_to: date | None = None,
        document_ids: Collection[str] = (),
    ) -> list[SearchResult]:
        """Vector and keyword search, fused with RRF, best first.

        Searches child chunks only, within whichever of the company, filing type,
        fiscal year, period end dates (inclusive) and documents are given.
        """

    async def fetch_ranges(
        self, collection: str, ranges: Sequence[ChunkRange]
    ) -> list[list[SearchResult]]:
        """The chunks of each range, in document order. Empty if a lookup failed."""

    async def list_filings(self, collection: str, company_name: str) -> list[ChunkMetadata]:
        """One entry per document of a company."""


def create_store() -> VectorStore:
    """The store selected by `settings.vector_store`."""
    if settings.vector_store == "turbopuffer":
        if not settings.turbopuffer_api_key:
            raise ValueError("VECTOR_STORE=turbopuffer needs TURBOPUFFER_API_KEY")
        return TurbopufferStore(AsyncTurbopuffer(
            api_key=settings.turbopuffer_api_key, region=settings.turbopuffer_region
        ))
    return QdrantStore(
        AsyncQdrantClient(host=settings.qdrant_host, port=settings.qdrant_port)
    )


def _to_fields(chunk: Chunk) -> dict[str, Any]:
    """The chunk's text and metadata, as stored next to its vectors."""
    meta = chunk.metadata
    return {
        "text": chunk.text,
        "document_id": meta.document_id,
        "source_file": meta.source_file,
        "company_name": meta.company_name,
        "filing_type": meta.filing_type,
        "fiscal_year": meta.fiscal_year,
        "period_end": meta.period_end.isoformat() if meta.period_end else None,
        "page_number": meta.page_number,
        "chunk_type": meta.chunk_type,
        "parent_id": meta.parent_id,
        "content_type": meta.content_type,
        "sequence_index": meta.sequence_index,
    }


def _to_metadata(fields: dict[str, Any]) -> ChunkMetadata:
    return ChunkMetadata(
        document_id=fields.get("document_id", ""),
        source_file=fields.get("source_file", ""),
        company_name=fields.get("company_name", ""),
        filing_type=fields.get("filing_type", ""),
        fiscal_year=fields.get("fiscal_year"),
        period_end=fields.get("period_end"),
        page_number=fields.get("page_number", 0),
        chunk_type=fields.get("chunk_type", "child"),
        parent_id=fields.get("parent_id"),
        content_type=fields.get("content_type", "text"),
        sequence_index=fields.get("sequence_index", 0),
    )


def _match(key: str, value: str | int) -> models.FieldCondition:
    return models.FieldCondition(key=key, match=models.MatchValue(value=value))


class QdrantStore:
    """Named vectors "dense" and "sparse" (BM25), fused by Qdrant."""

    def __init__(self, client: AsyncQdrantClient, embedder: Embedder | None = None) -> None:
        self._client = client
        # Only makes the sparse vectors; its dense model is never loaded.
        self._embedder = embedder or Embedder()

    async def check(self) -> None:
        await self._client.get_collections()

    async def close(self) -> None:
        await self._client.close()

    async def ensure_collection(self, collection: str, dense_dim: int) -> None:
        existing = await self._client.get_collections()
        if collection in [c.name for c in existing.collections]:
            info = await self._client.get_collection(collection)
            size = info.config.params.vectors["dense"].size  # type: ignore[index]
            if size != dense_dim:
                raise ValueError(
                    f"Collection '{collection}' holds {size}-dimension vectors, but "
                    f"{settings.embedding_model} makes {dense_dim}. Ingest into a new "
                    "collection, or set EMBEDDING_MODEL to the model it was built with."
                )
        else:
            await self._client.create_collection(
                collection_name=collection,
                vectors_config={
                    "dense": models.VectorParams(
                        size=dense_dim, distance=models.Distance.COSINE
                    ),
                },
                sparse_vectors_config={
                    "sparse": models.SparseVectorParams(modifier=models.Modifier.IDF),
                },
            )

        # Safe to repeat. document_id and sequence_index: neighbour expansion and
        # the filing list. period_end: Qdrant compares dates only with an index.
        indexes = {
            "document_id": models.PayloadSchemaType.KEYWORD,
            "sequence_index": models.PayloadSchemaType.INTEGER,
            "period_end": models.PayloadSchemaType.DATETIME,
        }
        for name, schema in indexes.items():
            await self._client.create_payload_index(
                collection_name=collection, field_name=name, field_schema=schema
            )

    async def upsert(
        self,
        collection: str,
        chunks: Sequence[Chunk],
        search_texts: Sequence[str],
        dense_vectors: Sequence[list[float]],
    ) -> None:
        sparse_vectors = self._embedder.embed_sparse(list(search_texts))
        await self._client.upsert(
            collection_name=collection,
            points=[
                models.PointStruct(
                    id=chunk.id,
                    vector={"dense": dense, "sparse": models.SparseVector(**sparse)},
                    payload=_to_fields(chunk),
                )
                for chunk, dense, sparse in zip(
                    chunks, dense_vectors, sparse_vectors, strict=True
                )
            ],
        )

    async def delete_document(self, collection: str, document_id: str) -> None:
        await self._client.delete(
            collection_name=collection,
            points_selector=models.FilterSelector(
                filter=models.Filter(must=[_match("document_id", document_id)])
            ),
        )

    async def hybrid_search(
        self,
        collection: str,
        query_text: str,
        dense_vector: list[float],
        top_k: int = 50,
        company_name: str = "",
        filing_type: str = "",
        fiscal_year: int = 0,
        period_end_from: date | None = None,
        period_end_to: date | None = None,
        document_ids: Collection[str] = (),
    ) -> list[SearchResult]:
        equals: dict[str, str | int] = {
            "company_name": company_name,
            "filing_type": filing_type,
            "fiscal_year": fiscal_year,
        }
        must: list[models.Condition] = [
            _match("chunk_type", "child"),
            *(_match(key, value) for key, value in equals.items() if value),
        ]
        if period_end_from or period_end_to:
            must.append(models.FieldCondition(
                key="period_end",
                range=models.DatetimeRange(gte=period_end_from, lte=period_end_to),
            ))
        if document_ids:
            must.append(models.FieldCondition(
                key="document_id", match=models.MatchAny(any=list(document_ids))
            ))
        query_filter = models.Filter(must=must)
        sparse = self._embedder.embed_query_sparse(query_text)

        response = await self._client.query_points(
            collection_name=collection,
            prefetch=[
                models.Prefetch(
                    query=dense_vector, using="dense", limit=top_k, filter=query_filter
                ),
                models.Prefetch(
                    query=models.SparseVector(**sparse),
                    using="sparse", limit=top_k, filter=query_filter,
                ),
            ],
            # k=2 is Qdrant's default. Weights follow the prefetch order above.
            query=models.RrfQuery(
                rrf=models.Rrf(k=2, weights=[settings.rrf_dense_weight, 1.0])
            ),
            limit=top_k,
        )
        return [_to_result(point, point.score or 0.0) for point in response.points]

    async def fetch_ranges(
        self, collection: str, ranges: Sequence[ChunkRange]
    ) -> list[list[SearchResult]]:
        return list(await asyncio.gather(*(self._fetch_range(collection, r) for r in ranges)))

    async def _fetch_range(self, collection: str, wanted: ChunkRange) -> list[SearchResult]:
        try:
            points, _ = await self._client.scroll(
                collection_name=collection,
                scroll_filter=models.Filter(must=[
                    _match("document_id", wanted.document_id),
                    models.FieldCondition(
                        key="sequence_index",
                        range=models.Range(gte=wanted.first, lte=wanted.last),
                    ),
                ]),
                limit=wanted.last - wanted.first + 1,
                with_payload=True,
                with_vectors=False,
            )
        except Exception:
            logger.warning("Failed to fetch %s", wanted, exc_info=True)
            return []
        return sorted(
            (_to_result(point) for point in points),
            key=lambda r: r.metadata.sequence_index,
        )

    async def list_filings(self, collection: str, company_name: str) -> list[ChunkMetadata]:
        # Every document has exactly one first chunk.
        points, _ = await self._client.scroll(
            collection_name=collection,
            scroll_filter=models.Filter(must=[
                _match("company_name", company_name),
                _match("sequence_index", 0),
            ]),
            limit=1000,
            with_payload=[
                "document_id", "source_file", "company_name", "filing_type", "fiscal_year",
                "period_end",
            ],
            with_vectors=False,
        )
        return [_to_metadata(point.payload or {}) for point in points]


def _to_result(point: models.ScoredPoint | models.Record, score: float = 0.0) -> SearchResult:
    fields = point.payload or {}
    return SearchResult(
        chunk_id=str(point.id),
        text=fields.get("text", ""),
        score=score,
        metadata=_to_metadata(fields),
    )


# What turbopuffer stores for each chunk, besides its ID and vector. "filterable"
# costs storage, so it is only on where a filter uses the field.
_TURBOPUFFER_FIELDS: dict[str, Any] = {
    "text": {"type": "string", "filterable": False},
    "document_id": {"type": "string"},
    "source_file": {"type": "string", "filterable": False},
    "company_name": {"type": "string"},
    "filing_type": {"type": "string"},
    "fiscal_year": {"type": "int"},
    # An ISO date sorts correctly as text, and comes back as it was written.
    "period_end": {"type": "string"},
    "page_number": {"type": "int", "filterable": False},
    "chunk_type": {"type": "string"},
    "parent_id": {"type": "string", "filterable": False},
    "content_type": {"type": "string", "filterable": False},
    "sequence_index": {"type": "int"},
}
_TURBOPUFFER_MAX_QUERIES = 16  # per request


class TurbopufferStore:
    """One namespace per collection, with vector and BM25 search fused by turbopuffer."""

    def __init__(self, client: AsyncTurbopuffer) -> None:
        self._client = client

    async def check(self) -> None:
        await self._client.namespaces(page_size=1)

    async def close(self) -> None:
        await self._client.close()

    async def ensure_collection(self, collection: str, dense_dim: int) -> None:
        namespace = self._client.namespace(collection)
        vector_type = f"[{dense_dim}]f32"
        try:
            stored = (await namespace.metadata()).schema_["vector"].type
        except NotFoundError:
            await namespace.write(
                create_namespace=True,
                distance_metric="cosine_distance",
                schema={
                    "id": {"type": "uuid"},
                    "vector": {"type": vector_type, "ann": True},
                    # The same rules as Qdrant/bm25, the model QdrantStore uses.
                    "search_text": {"type": "string", "full_text_search": {
                        "language": "english", "stemming": True, "remove_stopwords": True,
                        "k1": 1.2, "b": 0.75,
                    }},
                    **_TURBOPUFFER_FIELDS,
                },
            )
            return
        if stored != vector_type:
            raise ValueError(
                f"Collection '{collection}' holds {stored} vectors, but "
                f"{settings.embedding_model} makes {vector_type}. Ingest into a new "
                "collection, or set EMBEDDING_MODEL to the model it was built with."
            )

    async def upsert(
        self,
        collection: str,
        chunks: Sequence[Chunk],
        search_texts: Sequence[str],
        dense_vectors: Sequence[list[float]],
    ) -> None:
        await self._client.namespace(collection).write(
            distance_metric="cosine_distance",
            upsert_rows=[
                _to_fields(chunk)  # type: ignore[misc]
                | {"id": chunk.id, "vector": dense, "search_text": _words(search_text)}
                for chunk, search_text, dense in zip(
                    chunks, search_texts, dense_vectors, strict=True
                )
            ],
        )

    async def delete_document(self, collection: str, document_id: str) -> None:
        await self._client.namespace(collection).write(
            delete_by_filter=("document_id", "Eq", document_id)
        )

    async def hybrid_search(
        self,
        collection: str,
        query_text: str,
        dense_vector: list[float],
        top_k: int = 50,
        company_name: str = "",
        filing_type: str = "",
        fiscal_year: int = 0,
        period_end_from: date | None = None,
        period_end_to: date | None = None,
        document_ids: Collection[str] = (),
    ) -> list[SearchResult]:
        equals = {
            "company_name": company_name,
            "filing_type": filing_type,
            "fiscal_year": fiscal_year,
        }
        must: list[Any] = [
            ("chunk_type", "Eq", "child"),
            *((key, "Eq", value) for key, value in equals.items() if value),
        ]
        if period_end_from:
            must.append(("period_end", "Gte", period_end_from.isoformat()))
        if period_end_to:
            # "Lte" also matches chunks without a date.
            must += [
                ("period_end", "NotEq", None),
                ("period_end", "Lte", period_end_to.isoformat()),
            ]
        if document_ids:
            must.append(("document_id", "In", list(document_ids)))

        # Weights follow the order of `rankings`.
        fusion: Any = ("RRF", {
            "rank_constant": 60, "weights": [settings.rrf_dense_weight, 1.0],
        })
        rankings: list[Any] = [
            ("vector", "ANN", dense_vector),
            # turbopuffer rejects a search for no words, and RRF of one search. A stop
            # word matches nothing, which leaves the ranking to the vector.
            ("search_text", "BM25", _words(query_text) or "the"),
        ]
        response = await self._client.namespace(collection).multi_query(
            queries=[
                {
                    "rank_by": rank_by,
                    "filters": ("And", must),
                    "limit": top_k,
                    "include_attributes": list(_TURBOPUFFER_FIELDS),
                }
                for rank_by in rankings
            ],
            rerank_by=fusion,
            limit=top_k,
        )
        rows: list[Any] = response.results[0].raw_rows or []
        return [_row_to_result(row, row["$dist"]) for row in rows]

    async def fetch_ranges(
        self, collection: str, ranges: Sequence[ChunkRange]
    ) -> list[list[SearchResult]]:
        batches = [
            ranges[i : i + _TURBOPUFFER_MAX_QUERIES]
            for i in range(0, len(ranges), _TURBOPUFFER_MAX_QUERIES)
        ]
        fetched = await asyncio.gather(*(self._fetch_batch(collection, b) for b in batches))
        return [chunks for batch in fetched for chunks in batch]

    async def _fetch_batch(
        self, collection: str, ranges: Sequence[ChunkRange]
    ) -> list[list[SearchResult]]:
        try:
            response = await self._client.namespace(collection).multi_query(queries=[
                {
                    "rank_by": ("sequence_index", "asc"),
                    "filters": ("And", [
                        ("document_id", "Eq", r.document_id),
                        ("sequence_index", "Gte", r.first),
                        ("sequence_index", "Lte", r.last),
                    ]),
                    "limit": r.last - r.first + 1,
                    "include_attributes": list(_TURBOPUFFER_FIELDS),
                }
                for r in ranges
            ])
        except Exception:
            logger.warning("Failed to fetch %s", ranges, exc_info=True)
            return [[] for _ in ranges]
        return [[_row_to_result(row) for row in r.raw_rows or []] for r in response.results]

    async def list_filings(self, collection: str, company_name: str) -> list[ChunkMetadata]:
        # Every document has exactly one first chunk.
        first_chunks: Any = ("And", [
            ("company_name", "Eq", company_name), ("sequence_index", "Eq", 0),
        ])
        response = await self._client.namespace(collection).query(
            rank_by=("id", "asc"),
            filters=first_chunks,
            limit=1000,
            include_attributes=[
                "document_id", "source_file", "company_name", "filing_type", "fiscal_year",
                "period_end",
            ],
        )
        return [_to_metadata(dict(row)) for row in response.raw_rows or []]


def _words(text: str) -> str:
    """Split words and numbers at punctuation, as Qdrant/bm25 does: "1,560" → "1 560".

    Doing it here means keyword matching doesn't depend on turbopuffer's tokenizer.
    """
    return " ".join(re.sub(r"[^\w]", " ", text).split())


def _row_to_result(row: Mapping[str, Any], score: float = 0.0) -> SearchResult:
    return SearchResult(
        chunk_id=str(row["id"]),
        text=row.get("text") or "",
        score=score,
        metadata=_to_metadata(dict(row)),
    )
