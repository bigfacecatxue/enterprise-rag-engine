from fastapi import APIRouter, Request

from rag_engine.models.schemas import HealthResponse

router = APIRouter()


@router.get("/health", response_model=HealthResponse)
async def health_check(request: Request) -> HealthResponse:
    qdrant_status = "disconnected"
    try:
        client = request.app.state.qdrant
        await client.get_collections()
        qdrant_status = "connected"
    except Exception:
        pass

    status = "healthy" if qdrant_status == "connected" else "degraded"
    return HealthResponse(status=status, qdrant=qdrant_status)
