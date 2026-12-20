"""Retrieval engine: embed → hybrid search → (rerank) → generate answer."""

from __future__ import annotations

from collections.abc import AsyncIterator

from qdrant_client import AsyncQdrantClient

from rag_engine.config import settings
from rag_engine.ingestion.embedder import Embedder
from rag_engine.llm.generator import AnswerGenerator
from rag_engine.models.schemas import (
    QueryResponse,
    SearchResult,
    SSEAnswerChunkEvent,
    SSEDoneEvent,
    SSEErrorEvent,
    SSEEvent,
    SSESourcesEvent,
)
from rag_engine.retrieval.expander import QueryExpander
from rag_engine.retrieval.reranker import Reranker
from rag_engine.retrieval.search import expand_to_neighbours, hybrid_search


async def rank_chunks(
    client: AsyncQdrantClient,
    query: str,
    collection_name: str = "",
    company_name: str = "",
    filing_type: str = "",
    fiscal_year: int = 0,
    top_k: int = 0,
    top_n: int = 0,
    embedder: Embedder | None = None,
    reranker: Reranker | None = None,
    expander: QueryExpander | None = None,
) -> list[SearchResult]:
    """Find the `top_n` best chunks, best first, before neighbours are added.

    The eval calls this too, so it measures what users get. Reranking happens
    when a reranker is passed in or `settings.rerank_enabled` is on.
    """
    if embedder is None:
        embedder = Embedder()
    if reranker is None and settings.rerank_enabled:
        reranker = Reranker()
    if expander is None:
        expander = QueryExpander()
    n = top_n or settings.rerank_top_n

    # The expanded query is only for search; reranking uses the original.
    expanded_query = expander.expand(query)

    results = await hybrid_search(
        client=client,
        collection_name=collection_name or settings.collection_name,
        dense_vector=embedder.embed_query(expanded_query),
        sparse_vector=embedder.embed_query_sparse(expanded_query),
        top_k=top_k or settings.retrieval_top_k,
        company_name=company_name,
        filing_type=filing_type,
        fiscal_year=fiscal_year,
    )
    if reranker is None:
        return results[:n]
    return reranker.rerank(query=query, results=results, top_n=n)


async def retrieve(
    client: AsyncQdrantClient,
    query: str,
    collection_name: str = "",
    company_name: str = "",
    filing_type: str = "",
    fiscal_year: int = 0,
    top_k: int = 0,
    top_n: int = 0,
    embedder: Embedder | None = None,
    reranker: Reranker | None = None,
    generator: AnswerGenerator | None = None,
    expander: QueryExpander | None = None,
) -> QueryResponse:
    """Orchestrate retrieval: expand → embed → hybrid search → (rerank) → generate."""
    collection = collection_name or settings.collection_name
    if generator is None:
        generator = AnswerGenerator()

    ranked = await rank_chunks(
        client=client,
        query=query,
        collection_name=collection,
        company_name=company_name,
        filing_type=filing_type,
        fiscal_year=fiscal_year,
        top_k=top_k,
        top_n=top_n,
        embedder=embedder,
        reranker=reranker,
        expander=expander,
    )

    # Add the neighbouring chunks for richer context
    sources = await expand_to_neighbours(client, collection, ranked)

    # Generate answer with original query
    answer = await generator.generate(query=query, sources=sources)

    return QueryResponse(answer=answer, sources=sources)


async def retrieve_stream(
    client: AsyncQdrantClient,
    query: str,
    collection_name: str = "",
    company_name: str = "",
    filing_type: str = "",
    fiscal_year: int = 0,
    top_k: int = 0,
    top_n: int = 0,
    embedder: Embedder | None = None,
    reranker: Reranker | None = None,
    generator: AnswerGenerator | None = None,
    expander: QueryExpander | None = None,
) -> AsyncIterator[SSEEvent]:
    """Streaming retrieval: expand → embed → search → (rerank) → stream answer."""
    try:
        collection = collection_name or settings.collection_name
        if generator is None:
            generator = AnswerGenerator()

        ranked = await rank_chunks(
            client=client,
            query=query,
            collection_name=collection,
            company_name=company_name,
            filing_type=filing_type,
            fiscal_year=fiscal_year,
            top_k=top_k,
            top_n=top_n,
            embedder=embedder,
            reranker=reranker,
            expander=expander,
        )

        # Add the neighbouring chunks for richer context
        sources = await expand_to_neighbours(client, collection, ranked)

        yield SSESourcesEvent(sources=sources)

        async for chunk in generator.generate_stream(query=query, sources=sources):
            yield SSEAnswerChunkEvent(text=chunk)

        yield SSEDoneEvent()

    except Exception as exc:
        yield SSEErrorEvent(message=str(exc))
