from typing import Literal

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
    chunk_type: str = "child"  # always "child" with pseudo-parents; kept for compat
    parent_id: str | None = None
    content_type: str = "text"  # "text", "table", or "mixed"
    # Global child position within its document — used at retrieval time
    # to fetch neighbours via Qdrant range filter (vector-DB-native parent
    # expansion), so we don't store separate parent objects.
    sequence_index: int = 0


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


# --- SSE event schemas ---


class SSESourcesEvent(BaseModel):
    type: Literal["sources"] = "sources"
    sources: list[SearchResult]


class SSEAnswerChunkEvent(BaseModel):
    type: Literal["answer_chunk"] = "answer_chunk"
    text: str


class SSEDoneEvent(BaseModel):
    type: Literal["done"] = "done"


class SSEErrorEvent(BaseModel):
    type: Literal["error"] = "error"
    message: str


SSEEvent = SSESourcesEvent | SSEAnswerChunkEvent | SSEDoneEvent | SSEErrorEvent
