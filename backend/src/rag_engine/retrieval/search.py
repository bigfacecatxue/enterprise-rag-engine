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


async def expand_to_parents(
    client: AsyncQdrantClient,
    collection_name: str,
    results: list[SearchResult],
) -> list[SearchResult]:
    """Expand reranked children into merged sliding-window parent blocks.

    Each child has a unique parent (1:1) whose payload carries `child_ids`
    (the ordered window) and `start_index` (window's first child position).
    Adjacent or overlapping windows are merged into a single contiguous
    block; the union of children is fetched and concatenated. Output is
    ranked by the best child score within each merged block.
    """
    if not results:
        return results

    # Keep the best-scored child per parent. With 1:1 sliding-window mapping
    # parents are unique, but this guards against collection drift.
    best_child_per_parent: dict[str, SearchResult] = {}
    no_parent: list[SearchResult] = []
    for r in results:
        pid = r.metadata.parent_id
        if not pid:
            no_parent.append(r)
            continue
        existing = best_child_per_parent.get(pid)
        if existing is None or r.score > existing.score:
            best_child_per_parent[pid] = r

    if not best_child_per_parent:
        return results

    # Fetch parents to read their window descriptors.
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

    # Each parent → (doc_id, start, end_exclusive, child_ids, contributing child).
    # doc_id is required because child indices are per-document, so windows
    # from different documents must NEVER merge even if their indices overlap.
    parent_info: list[tuple[str, int, int, list[str], SearchResult]] = []
    for point in parent_points:
        payload = point.payload or {}
        cids = payload.get("child_ids") or []
        if not cids:
            continue
        doc_id = payload.get("document_id", "")
        start = int(payload.get("start_index", 0))
        end = start + len(cids)
        pid = str(point.id)
        contributing = best_child_per_parent.get(pid)
        if contributing is None:
            continue
        parent_info.append((doc_id, start, end, list(cids), contributing))

    if not parent_info:
        return results

    # Sort by (doc_id, start); merge overlapping/adjacent ranges within the
    # same doc only.
    parent_info.sort(key=lambda x: (x[0], x[1]))
    merged: list[tuple[str, int, int, list[str], list[SearchResult]]] = []
    for doc_id, start, end, cids, contributing in parent_info:
        if (
            merged
            and merged[-1][0] == doc_id
            and start <= merged[-1][2]
        ):
            m_doc, m_start, m_end, m_cids, m_children = merged[-1]
            new_end = max(m_end, end)
            extra = cids[m_end - start:] if m_end > start else cids
            merged[-1] = (
                m_doc,
                m_start,
                new_end,
                m_cids + extra,
                m_children + [contributing],
            )
        else:
            merged.append((doc_id, start, end, cids, [contributing]))

    # Fetch text for all unique children referenced by merged blocks.
    all_child_ids: list[str] = []
    seen: set[str] = set()
    for _, _, _, cids, _ in merged:
        for cid in cids:
            if cid not in seen:
                seen.add(cid)
                all_child_ids.append(cid)

    child_text_map: dict[str, str] = {r.chunk_id: r.text for r in results}
    missing = [cid for cid in all_child_ids if cid not in child_text_map]
    if missing:
        try:
            child_points = await client.retrieve(
                collection_name=collection_name,
                ids=missing,
                with_payload=True,
            )
            for point in child_points:
                payload = point.payload or {}
                child_text_map[str(point.id)] = payload.get("text", "")
        except Exception:
            logger.warning("Failed to fetch child texts for merged parents")

    expanded: list[SearchResult] = []
    for _, _, _, cids, contributing in merged:
        merged_text = "\n\n".join(child_text_map.get(cid, "") for cid in cids)
        best = max(contributing, key=lambda r: r.score)
        expanded.append(SearchResult(
            chunk_id=best.chunk_id,
            text=merged_text,
            score=best.score,
            metadata=ChunkMetadata(
                document_id=best.metadata.document_id,
                source_file=best.metadata.source_file,
                company_name=best.metadata.company_name,
                page_number=best.metadata.page_number,
                chunk_type="parent",
                parent_id=best.metadata.parent_id,
                content_type=best.metadata.content_type,
            ),
        ))

    expanded.sort(key=lambda r: r.score, reverse=True)
    return expanded + no_parent
