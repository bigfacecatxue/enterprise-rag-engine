"""Vector store: every turbopuffer call the engine makes goes through here."""

from __future__ import annotations

import asyncio
import logging
import re
from collections.abc import Collection, Mapping, Sequence
from datetime import date
from typing import Any, NamedTuple

from turbopuffer import AsyncTurbopuffer, NotFoundError

from rag_engine.config import settings
from rag_engine.models.schemas import Chunk, ChunkMetadata, SearchResult

logger = logging.getLogger(__name__)


class ChunkRange(NamedTuple):
    """Chunks `first` to `last` (inclusive) of one document."""

    document_id: str
    first: int
    last: int


def create_store() -> VectorStore:
    """The store for the account and region in the settings."""
    if not settings.turbopuffer_api_key:
        raise ValueError("TURBOPUFFER_API_KEY is not set")
    return VectorStore(AsyncTurbopuffer(
        api_key=settings.turbopuffer_api_key, region=settings.turbopuffer_region
    ))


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


# What turbopuffer stores for each chunk, besides its ID and vector. "filterable"
# costs storage, so it is only on where a filter uses the field.
_FIELDS: dict[str, Any] = {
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
_MAX_QUERIES = 16  # per request


class VectorStore:
    """One turbopuffer namespace per collection, with vector and keyword (BM25) search."""

    def __init__(self, client: AsyncTurbopuffer) -> None:
        self._client = client

    async def check(self) -> None:
        """Raise if turbopuffer can't be reached or rejects the key."""
        await self._client.namespaces(page_size=1)

    async def close(self) -> None:
        await self._client.close()

    async def ensure_collection(self, collection: str, dense_dim: int) -> None:
        """Create the collection if needed.

        Raises ValueError if it was built for another vector size.
        """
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
                    "search_text": {"type": "string", "full_text_search": {
                        "language": "english", "stemming": True, "remove_stopwords": True,
                        "k1": 1.2, "b": 0.75,
                    }},
                    **_FIELDS,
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
        """Store chunks. `search_texts` is what keyword search sees of each one."""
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

    async def delete_collection(self, collection: str) -> None:
        """Delete a collection and everything in it, if it exists."""
        namespace = self._client.namespace(collection)
        if await namespace.exists():
            await namespace.delete_all()

    async def delete_document(self, collection: str, document_id: str) -> None:
        """Delete every chunk of a document."""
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
        """Vector and keyword search, fused with RRF, best first.

        Searches child chunks only, within whichever of the company, filing type,
        fiscal year, period end dates (inclusive) and documents are given.
        """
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
                    "include_attributes": list(_FIELDS),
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
        """The chunks of each range, in document order. Empty if a lookup failed."""
        batches = [
            ranges[i : i + _MAX_QUERIES]
            for i in range(0, len(ranges), _MAX_QUERIES)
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
                    "include_attributes": list(_FIELDS),
                }
                for r in ranges
            ])
        except Exception:
            logger.warning("Failed to fetch %s", ranges, exc_info=True)
            return [[] for _ in ranges]
        return [[_row_to_result(row) for row in r.raw_rows or []] for r in response.results]

    async def list_filings(self, collection: str, company_name: str) -> list[ChunkMetadata]:
        """One entry per document of a company."""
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
    """Split words and numbers at punctuation: "1,560" → "1 560".

    Doing it here, for chunks and questions alike, means keyword matching doesn't
    depend on how turbopuffer's tokenizer treats punctuation.
    """
    return " ".join(re.sub(r"[^\w]", " ", text).split())


def _row_to_result(row: Mapping[str, Any], score: float = 0.0) -> SearchResult:
    return SearchResult(
        chunk_id=str(row["id"]),
        text=row.get("text") or "",
        score=score,
        metadata=_to_metadata(dict(row)),
    )
