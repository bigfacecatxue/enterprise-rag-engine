from pydantic import BaseModel


class HealthResponse(BaseModel):
    status: str
    qdrant: str


class QueryRequest(BaseModel):
    query: str
    top_k: int = 5


class QueryResponse(BaseModel):
    answer: str
    sources: list[str] = []


class IngestRequest(BaseModel):
    collection: str
    texts: list[str]


class IngestResponse(BaseModel):
    status: str
    count: int
