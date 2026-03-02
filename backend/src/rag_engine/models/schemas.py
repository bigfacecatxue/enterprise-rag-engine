from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str
    qdrant: str


# --- Ingestion schemas ---


class ChunkMetadata(BaseModel):
    document_id: str
    source_file: str
    company_name: str = ""
    page_number: int = 0
    chunk_type: str = "child"  # "parent" or "child"
    parent_id: str | None = None


class Chunk(BaseModel):
    id: str
    text: str
    metadata: ChunkMetadata


class IngestResponse(BaseModel):
    status: str
    document_id: str
    chunks_created: int


# --- Query / Retrieval schemas ---


class SearchResult(BaseModel):
    chunk_id: str
    text: str
    score: float
    metadata: ChunkMetadata


class QueryRequest(BaseModel):
    query: str
    top_k: int = 5
    company_name: str = ""
    collection: str = ""


class QueryResponse(BaseModel):
    answer: str
    sources: list[SearchResult] = Field(default_factory=list)
