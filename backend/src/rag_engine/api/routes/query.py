"""Query endpoint: accepts search queries and returns ranked results."""

from fastapi import APIRouter, Request

from rag_engine.models.schemas import QueryRequest, QueryResponse
from rag_engine.retrieval.engine import retrieve

router = APIRouter(prefix="/query", tags=["query"])


@router.post("/", response_model=QueryResponse)
async def query(request: Request, body: QueryRequest) -> QueryResponse:
    """Query the RAG engine: embed → hybrid search → rerank → return."""
    client = request.app.state.qdrant
    embedder = getattr(request.app.state, "embedder", None)
    reranker = getattr(request.app.state, "reranker", None)
    generator = getattr(request.app.state, "generator", None)

    return await retrieve(
        client=client,
        query=body.query,
        collection_name=body.collection,
        company_name=body.company_name,
        top_k=body.top_k,
        embedder=embedder,
        reranker=reranker,
        generator=generator,
    )
