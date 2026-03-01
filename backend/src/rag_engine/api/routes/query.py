from fastapi import APIRouter

router = APIRouter(prefix="/query", tags=["query"])


@router.post("/")
async def query() -> dict[str, str]:
    return {"message": "Not implemented — coming in milestone 2"}
