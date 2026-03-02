"""Hybrid search (dense + sparse) via Qdrant's prefetch/RRF fusion."""

from __future__ import annotations

from qdrant_client import AsyncQdrantClient, models

from rag_engine.models.schemas import ChunkMetadata, SearchResult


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
