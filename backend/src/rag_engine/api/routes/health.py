from fastapi import APIRouter, Request

from rag_engine.models.schemas import HealthResponse

router = APIRouter()


@router.get("/health", response_model=HealthResponse)
async def health_check(request: Request) -> HealthResponse:
    store_status = "disconnected"
    try:
        await request.app.state.store.check()
        store_status = "connected"
    except Exception:
        pass

    status = "healthy" if store_status == "connected" else "degraded"
    return HealthResponse(status=status, vector_store=store_status)
