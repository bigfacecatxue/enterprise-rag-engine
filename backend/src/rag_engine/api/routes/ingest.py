from fastapi import APIRouter

router = APIRouter(prefix="/ingest", tags=["ingest"])


@router.post("/")
async def ingest() -> dict[str, str]:
    return {"message": "Not implemented — coming in milestone 2"}
