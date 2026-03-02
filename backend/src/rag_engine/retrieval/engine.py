"""Retrieval engine: embed → hybrid search → rerank → generate answer."""

from __future__ import annotations

from qdrant_client import AsyncQdrantClient

from rag_engine.config import settings
from rag_engine.ingestion.embedder import Embedder
from rag_engine.llm.generator import AnswerGenerator
from rag_engine.models.schemas import QueryResponse, SearchResult
from rag_engine.retrieval.reranker import Reranker
from rag_engine.retrieval.search import hybrid_search


async def retrieve(
    client: AsyncQdrantClient,
    query: str,
    collection_name: str = "",
    company_name: str = "",
    top_k: int = 0,
    top_n: int = 0,
    embedder: Embedder | None = None,
    reranker: Reranker | None = None,
    generator: AnswerGenerator | None = None,
) -> QueryResponse:
    """Orchestrate retrieval: embed query → hybrid search → rerank → generate answer."""
    collection = collection_name or settings.collection_name
    k = top_k or settings.retrieval_top_k
    n = top_n or settings.rerank_top_n

    if embedder is None:
        embedder = Embedder()
    if reranker is None:
        reranker = Reranker()
    if generator is None:
        generator = AnswerGenerator()

    # Embed query
    dense_vector = embedder.embed_query(query)
    sparse_vector = embedder.embed_query_sparse(query)

    # Hybrid search
    results: list[SearchResult] = await hybrid_search(
        client=client,
        collection_name=collection,
        dense_vector=dense_vector,
        sparse_vector=sparse_vector,
        top_k=k,
        company_name=company_name,
    )

    # Rerank
    reranked = reranker.rerank(query=query, results=results, top_n=n)

    # Generate answer (falls back to top chunk text if no API key)
    answer = await generator.generate(query=query, sources=reranked)

    return QueryResponse(answer=answer, sources=reranked)
