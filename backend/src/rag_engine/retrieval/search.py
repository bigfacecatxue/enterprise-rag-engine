"""Hybrid search (dense + sparse) via Qdrant's prefetch/RRF fusion."""

from __future__ import annotations

import logging

from qdrant_client import AsyncQdrantClient, models

from rag_engine.models.schemas import ChunkMetadata, SearchResult

logger = logging.getLogger(__name__)


async def hybrid_search(
    client: AsyncQdrantClient,
    collection_name: str,
    dense_vector: list[float],
    sparse_vector: dict,
    top_k: int = 50,
    company_name: str = "",
) -> list[SearchResult]:
    """Perform hybrid search using Qdrant's prefetch + RRF fusion.

    Filters to child chunks only. Optional company_name filter.
    """
    # Build filter conditions
    conditions: list[models.Condition] = [
        models.FieldCondition(
            key="chunk_type",
            match=models.MatchValue(value="child"),
        ),
    ]
    if company_name:
        conditions.append(
            models.FieldCondition(
                key="company_name",
                match=models.MatchValue(value=company_name),
            )
        )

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
        query=models.FusionQuery(fusion=models.Fusion.RRF),
        limit=top_k,
    )

    search_results: list[SearchResult] = []
    for point in results.points:
        payload = point.payload or {}
        search_results.append(
            SearchResult(
                chunk_id=str(point.id),
                text=payload.get("text", ""),
                score=point.score if point.score is not None else 0.0,
                metadata=ChunkMetadata(
                    document_id=payload.get("document_id", ""),
                    source_file=payload.get("source_file", ""),
                    company_name=payload.get("company_name", ""),
                    page_number=payload.get("page_number", 0),
                    chunk_type=payload.get("chunk_type", "child"),
                    parent_id=payload.get("parent_id"),
                ),
            )
        )

    return search_results


def merge_search_results(
    *result_lists: list[SearchResult],
) -> list[SearchResult]:
    """Merge multiple search result lists, deduplicating by chunk_id.

    When the same chunk appears in multiple lists, the highest score is kept.
    Returns merged results sorted by score descending.
    """
    best: dict[str, SearchResult] = {}
    for results in result_lists:
        for r in results:
            if r.chunk_id not in best or r.score > best[r.chunk_id].score:
                best[r.chunk_id] = r
    return sorted(best.values(), key=lambda r: r.score, reverse=True)


async def expand_to_parents(
    client: AsyncQdrantClient,
    collection_name: str,
    results: list[SearchResult],
) -> list[SearchResult]:
    """Replace child chunk text with parent chunk text.

    Looks up each child's parent_id in Qdrant and substitutes the parent text.
    Deduplicates: if multiple children share a parent, only the highest-scored
    child is kept (with the parent's text). Children without a parent_id are
    kept as-is.
    """
    if not results:
        return results

    # Collect unique parent IDs, keeping the best-scored child per parent
    best_child_per_parent: dict[str, SearchResult] = {}
    no_parent: list[SearchResult] = []

    for r in results:
        pid = r.metadata.parent_id
        if not pid:
            no_parent.append(r)
            continue
        if pid not in best_child_per_parent or r.score > best_child_per_parent[pid].score:
            best_child_per_parent[pid] = r

    if not best_child_per_parent:
        return results

    # Batch-fetch parent points from Qdrant
    parent_ids = list(best_child_per_parent.keys())
    try:
        parent_points = await client.retrieve(
            collection_name=collection_name,
            ids=parent_ids,
            with_payload=True,
        )
    except Exception:
        logger.warning("Failed to fetch parent chunks, returning child results")
        return results

    # Build parent_id → parent_text map
    parent_text_map: dict[str, str] = {}
    for point in parent_points:
        payload = point.payload or {}
        parent_text_map[str(point.id)] = payload.get("text", "")

    # Build expanded results: parent text replaces child text, preserve child score/order
    expanded: list[SearchResult] = []
    seen_parents: set[str] = set()

    for r in results:
        pid = r.metadata.parent_id
        if not pid:
            expanded.append(r)
            continue
        # Skip duplicate parents (keep only the highest-scored child's entry)
        if pid in seen_parents:
            continue
        if best_child_per_parent.get(pid) is not r:
            continue
        seen_parents.add(pid)
        parent_text = parent_text_map.get(pid, r.text)
        expanded.append(SearchResult(
            chunk_id=r.chunk_id,
            text=parent_text,
            score=r.score,
            metadata=ChunkMetadata(
                document_id=r.metadata.document_id,
                source_file=r.metadata.source_file,
                company_name=r.metadata.company_name,
                page_number=r.metadata.page_number,
                chunk_type="parent",
                parent_id=pid,
                content_type=r.metadata.content_type,
            ),
        ))

    return expanded
