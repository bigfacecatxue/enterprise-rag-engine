"""Retrieval engine: embed → hybrid search → (rerank) → generate answer."""

from __future__ import annotations

import asyncio
import math
from collections.abc import AsyncIterator
from datetime import date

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
from rag_engine.retrieval.search import expand_to_neighbours, hybrid_search, list_filings
from rag_engine.retrieval.selector import FilingSelector


async def rank_chunks(
    client: AsyncQdrantClient,
    query: str,
    collection_name: str = "",
    company_name: str = "",
    filing_type: str = "",
    fiscal_year: int = 0,
    period_end_from: date | None = None,
    period_end_to: date | None = None,
    top_k: int = 0,
    top_n: int = 0,
    embedder: Embedder | None = None,
    reranker: Reranker | None = None,
    expander: QueryExpander | None = None,
    selector: FilingSelector | None = None,
) -> list[SearchResult]:
    """Find the `top_n` chunks to keep, in order, before neighbours are added.

    The eval calls this too, so it measures what users get. Reranking happens
    when a reranker is passed in or `settings.rerank_enabled` is on.

    With a company and no other filter, Claude may pick the filings the question
    is about. Then `settings.filing_selection_share` of the places in every top-k
    go to the picked filings and the rest to all filings, so a wrong pick costs
    some places instead of hiding the answer.
    """
    if embedder is None:
        embedder = Embedder()
    if reranker is None and settings.rerank_enabled:
        reranker = Reranker()
    if expander is None:
        expander = QueryExpander()
    if selector is None:
        selector = FilingSelector()
    n = top_n or settings.rerank_top_n
    collection = collection_name or settings.collection_name

    # The user's own filters already say where to look.
    choose = selector.enabled and company_name and not (
        filing_type or fiscal_year or period_end_from or period_end_to
    )
    filings = await list_filings(client, collection, company_name) if choose else []

    # The expanded query is only for search; reranking and selection use the original.
    expanded_query, picked = await asyncio.gather(
        asyncio.to_thread(expander.expand, query),
        asyncio.to_thread(selector.select, query, filings) if len(filings) > 1 else _none(),
    )

    dense = embedder.embed_query(expanded_query)
    sparse = embedder.embed_query_sparse(expanded_query)

    async def search(document_ids: list[str]) -> list[SearchResult]:
        return await hybrid_search(
            client=client,
            collection_name=collection,
            dense_vector=dense,
            sparse_vector=sparse,
            top_k=top_k or settings.retrieval_top_k,
            company_name=company_name,
            filing_type=filing_type,
            fiscal_year=fiscal_year,
            period_end_from=period_end_from,
            period_end_to=period_end_to,
            document_ids=document_ids,
        )

    if not picked:
        results = await search([])
        if reranker is None:
            return results[:n]
        return reranker.rerank(query=query, results=results, top_n=n)

    everywhere, in_picked = await asyncio.gather(search([]), search(picked))
    pool = list({r.chunk_id: r for r in everywhere + in_picked}.values())
    if reranker is not None:
        # One call scores both lists; Voyage scores each chunk on its own.
        pool = reranker.rerank(query=query, results=pool, top_n=len(pool))
    scored = {r.chunk_id: r for r in pool}

    def best_first(results: list[SearchResult]) -> list[SearchResult]:
        return sorted((scored[r.chunk_id] for r in results), key=lambda r: -r.score)

    return _mix(best_first(in_picked), best_first(everywhere), n, settings.filing_selection_share)


async def _none() -> list[str]:
    return []


def _mix(
    picked: list[SearchResult], everywhere: list[SearchResult], n: int, share: float
) -> list[SearchResult]:
    """Take from `picked` and `everywhere` so every top-k holds ceil(share * k) picked.

    With share 0.6 the order is picked, picked, all, picked, all, ...: the top 5
    holds 3 picked and 2 from all, the top 10 holds 6 and 4. If one list runs
    out, the other fills in.
    """
    out: list[SearchResult] = []
    used: set[str] = set()
    sources = {True: iter(picked), False: iter(everywhere)}

    def take(from_picked: bool) -> SearchResult | None:
        for r in sources[from_picked]:
            if r.chunk_id not in used:
                return r
        return None

    for k in range(1, n + 1):
        # Round before ceil: 0.6 * 5 is 3.0000000000000004 in floating point.
        want = math.ceil(round(share * k, 9)) > math.ceil(round(share * (k - 1), 9))
        r = take(want) or take(not want)
        if r is None:
            break
        out.append(r)
        used.add(r.chunk_id)
    return out


async def retrieve(
    client: AsyncQdrantClient,
    query: str,
    collection_name: str = "",
    company_name: str = "",
    filing_type: str = "",
    fiscal_year: int = 0,
    period_end_from: date | None = None,
    period_end_to: date | None = None,
    top_k: int = 0,
    top_n: int = 0,
    embedder: Embedder | None = None,
    reranker: Reranker | None = None,
    generator: AnswerGenerator | None = None,
    expander: QueryExpander | None = None,
    selector: FilingSelector | None = None,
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
        period_end_from=period_end_from,
        period_end_to=period_end_to,
        top_k=top_k,
        top_n=top_n,
        embedder=embedder,
        reranker=reranker,
        expander=expander,
        selector=selector,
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
    period_end_from: date | None = None,
    period_end_to: date | None = None,
    top_k: int = 0,
    top_n: int = 0,
    embedder: Embedder | None = None,
    reranker: Reranker | None = None,
    generator: AnswerGenerator | None = None,
    expander: QueryExpander | None = None,
    selector: FilingSelector | None = None,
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
            period_end_from=period_end_from,
            period_end_to=period_end_to,
            top_k=top_k,
            top_n=top_n,
            embedder=embedder,
            reranker=reranker,
            expander=expander,
            selector=selector,
        )

        # Add the neighbouring chunks for richer context
        sources = await expand_to_neighbours(client, collection, ranked)

        yield SSESourcesEvent(sources=sources)

        async for chunk in generator.generate_stream(query=query, sources=sources):
            yield SSEAnswerChunkEvent(text=chunk)

        yield SSEDoneEvent()

    except Exception as exc:
        yield SSEErrorEvent(message=str(exc))
