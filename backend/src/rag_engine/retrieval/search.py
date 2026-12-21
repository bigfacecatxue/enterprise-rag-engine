"""Hybrid search (dense + sparse) via Qdrant's prefetch/RRF fusion."""

from __future__ import annotations

import logging
from collections.abc import Collection
from datetime import date

from qdrant_client import AsyncQdrantClient, models

from rag_engine.config import settings
from rag_engine.models.schemas import ChunkMetadata, SearchResult

logger = logging.getLogger(__name__)


async def hybrid_search(
    client: AsyncQdrantClient,
    collection_name: str,
    dense_vector: list[float],
    sparse_vector: dict,
    top_k: int = 50,
    company_name: str = "",
    filing_type: str = "",
    fiscal_year: int = 0,
    period_end_from: date | None = None,
    period_end_to: date | None = None,
    document_ids: Collection[str] = (),
) -> list[SearchResult]:
    """Perform hybrid search using Qdrant's prefetch + RRF fusion.

    Filters to child chunks only, and to whichever of the company, filing type,
    fiscal year, period end dates (inclusive) and documents are given.
    """
    # Build filter conditions
    conditions: list[models.Condition] = [
        models.FieldCondition(
            key="chunk_type",
            match=models.MatchValue(value="child"),
        ),
    ]
    filters = {
        "company_name": company_name,
        "filing_type": filing_type,
        "fiscal_year": fiscal_year,
    }
    conditions += [
        models.FieldCondition(key=key, match=models.MatchValue(value=value))
        for key, value in filters.items()
        if value
    ]
    if period_end_from or period_end_to:
        conditions.append(models.FieldCondition(
            key="period_end",
            range=models.DatetimeRange(gte=period_end_from, lte=period_end_to),
        ))
    if document_ids:
        conditions.append(models.FieldCondition(
            key="document_id", match=models.MatchAny(any=list(document_ids))
        ))

    query_filter = models.Filter(must=conditions)

    # Prefetch: run dense and sparse searches separately, then fuse with RRF
    results = await client.query_points(
        collection_name=collection_name,
        prefetch=[
            models.Prefetch(
                query=dense_vector,
                using="dense",
                limit=top_k,
                filter=query_filter,
            ),
            models.Prefetch(
                query=models.SparseVector(
                    indices=sparse_vector["indices"],
                    values=sparse_vector["values"],
                ),
                using="sparse",
                limit=top_k,
                filter=query_filter,
            ),
        ],
        # k=2 is Qdrant's default. Weights follow the prefetch order above.
        query=models.RrfQuery(
            rrf=models.Rrf(k=2, weights=[settings.rrf_dense_weight, 1.0])
        ),
        limit=top_k,
    )

    return [
        SearchResult(
            chunk_id=str(point.id),
            text=(point.payload or {}).get("text", ""),
            score=point.score if point.score is not None else 0.0,
            metadata=_metadata(point.payload or {}),
        )
        for point in results.points
    ]


def _metadata(payload: dict) -> ChunkMetadata:
    return ChunkMetadata(
        document_id=payload.get("document_id", ""),
        source_file=payload.get("source_file", ""),
        company_name=payload.get("company_name", ""),
        filing_type=payload.get("filing_type", ""),
        fiscal_year=payload.get("fiscal_year"),
        period_end=payload.get("period_end"),
        page_number=payload.get("page_number", 0),
        chunk_type=payload.get("chunk_type", "child"),
        parent_id=payload.get("parent_id"),
        content_type=payload.get("content_type", "text"),
        sequence_index=payload.get("sequence_index", 0),
    )


async def list_filings(
    client: AsyncQdrantClient, collection_name: str, company_name: str
) -> list[ChunkMetadata]:
    """One entry per document of a company, read from its first chunk."""
    points, _ = await client.scroll(
        collection_name=collection_name,
        scroll_filter=models.Filter(must=[
            models.FieldCondition(key="company_name", match=models.MatchValue(value=company_name)),
            models.FieldCondition(key="sequence_index", match=models.MatchValue(value=0)),
        ]),
        limit=1000,
        with_payload=[
            "document_id", "source_file", "company_name", "filing_type", "fiscal_year",
            "period_end",
        ],
        with_vectors=False,
    )
    return [_metadata(p.payload or {}) for p in points]


async def expand_to_neighbours(
    client: AsyncQdrantClient,
    collection_name: str,
    results: list[SearchResult],
    radius: int | None = None,
) -> list[SearchResult]:
    """Expand each reranked child to its neighbouring children in the same doc.

    For each child at sequence_index `n` in `document_id` D, fetch siblings at
    indices `[n - radius, n + radius]`. Children belonging to the same merged
    range within the same document are concatenated in sequence order; ranges
    are ranked by the best contributing child's score (descending).

    `radius=0` is equivalent to a no-op (returns the inputs as-is).
    """
    if not results:
        return results

    r = settings.expand_radius if radius is None else radius
    if r <= 0:
        return results

    # Group reranked children by document_id; per doc, compute merged
    # neighbour ranges using the [seq-R, seq+R] window of each child.
    by_doc: dict[str, list[SearchResult]] = {}
    no_doc: list[SearchResult] = []
    for res in results:
        doc_id = res.metadata.document_id
        if not doc_id:
            no_doc.append(res)
            continue
        by_doc.setdefault(doc_id, []).append(res)

    expanded: list[SearchResult] = []

    for doc_id, doc_results in by_doc.items():
        # Sort children by sequence_index, then merge their [n-R, n+R] windows.
        doc_results_sorted = sorted(
            doc_results, key=lambda x: x.metadata.sequence_index
        )
        merged: list[tuple[int, int, list[SearchResult]]] = []
        for res in doc_results_sorted:
            n = res.metadata.sequence_index
            lo, hi = n - r, n + r
            if merged and lo <= merged[-1][1] + 1:
                m_lo, m_hi, m_children = merged[-1]
                merged[-1] = (m_lo, max(m_hi, hi), m_children + [res])
            else:
                merged.append((lo, hi, [res]))

        # For each merged range, fetch all children in [m_lo, m_hi] from Qdrant.
        for m_lo, m_hi, m_children in merged:
            try:
                points, _ = await client.scroll(
                    collection_name=collection_name,
                    scroll_filter=models.Filter(
                        must=[
                            models.FieldCondition(
                                key="document_id",
                                match=models.MatchValue(value=doc_id),
                            ),
                            models.FieldCondition(
                                key="sequence_index",
                                range=models.Range(
                                    gte=max(0, m_lo),
                                    lte=m_hi,
                                ),
                            ),
                        ]
                    ),
                    limit=(m_hi - max(0, m_lo) + 1),
                    with_payload=True,
                    with_vectors=False,
                )
            except Exception:
                logger.warning(
                    "Failed to fetch neighbours for doc %s [%d..%d]",
                    doc_id, m_lo, m_hi,
                )
                # Fall back to using the input children's text.
                expanded.extend(m_children)
                continue

            sorted_points = sorted(
                points,
                key=lambda p: int((p.payload or {}).get("sequence_index", 0)),
            )
            merged_text = "\n\n".join(
                (p.payload or {}).get("text", "") for p in sorted_points
            )

            best = max(m_children, key=lambda x: x.score)
            expanded.append(SearchResult(
                chunk_id=best.chunk_id,
                text=merged_text or best.text,
                score=best.score,
                metadata=best.metadata.model_copy(update={
                    "page_numbers": sorted({
                        int((p.payload or {}).get("page_number", 0))
                        for p in sorted_points
                    }),
                    "chunk_type": "parent",
                    "parent_id": None,
                }),
            ))

    expanded.sort(key=lambda x: x.score, reverse=True)
    return expanded + no_doc
