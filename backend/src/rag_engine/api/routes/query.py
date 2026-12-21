"""Query endpoint: accepts search queries and returns ranked results."""

from collections.abc import AsyncIterator

from fastapi import APIRouter, Request
from fastapi.responses import StreamingResponse

from rag_engine.models.schemas import QueryRequest, QueryResponse
from rag_engine.retrieval.engine import retrieve, retrieve_stream

router = APIRouter(prefix="/query", tags=["query"])


@router.post("/", response_model=QueryResponse)
async def query(request: Request, body: QueryRequest) -> QueryResponse:
    """Query the RAG engine: embed → hybrid search → (rerank) → answer."""
    client = request.app.state.qdrant
    embedder = getattr(request.app.state, "embedder", None)
    reranker = getattr(request.app.state, "reranker", None)
    generator = getattr(request.app.state, "generator", None)
    expander = getattr(request.app.state, "expander", None)
    selector = getattr(request.app.state, "selector", None)

    return await retrieve(
        client=client,
        query=body.query,
        collection_name=body.collection,
        company_name=body.company_name,
        filing_type=body.filing_type,
        fiscal_year=body.fiscal_year,
        period_end_from=body.period_end_from,
        period_end_to=body.period_end_to,
        top_k=body.top_k,
        top_n=body.top_n,
        embedder=embedder,
        reranker=reranker,
        generator=generator,
        expander=expander,
        selector=selector,
    )


@router.post("/stream")
async def query_stream(request: Request, body: QueryRequest) -> StreamingResponse:
    """Stream RAG results as Server-Sent Events."""
    client = request.app.state.qdrant
    embedder = getattr(request.app.state, "embedder", None)
    reranker = getattr(request.app.state, "reranker", None)
    generator = getattr(request.app.state, "generator", None)
    expander = getattr(request.app.state, "expander", None)
    selector = getattr(request.app.state, "selector", None)

    async def event_generator() -> AsyncIterator[str]:
        async for event in retrieve_stream(
            client=client,
            query=body.query,
            collection_name=body.collection,
            company_name=body.company_name,
            filing_type=body.filing_type,
            fiscal_year=body.fiscal_year,
            period_end_from=body.period_end_from,
            period_end_to=body.period_end_to,
            top_k=body.top_k,
            top_n=body.top_n,
            embedder=embedder,
            reranker=reranker,
            generator=generator,
            expander=expander,
            selector=selector,
        ):
            yield f"data: {event.model_dump_json()}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
