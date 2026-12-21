from datetime import date
from typing import Literal

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str
    vector_store: str


# --- Ingestion schemas ---


class ChunkMetadata(BaseModel):
    document_id: str
    source_file: str
    company_name: str = ""
    filing_type: str = ""  # "10-K", "10-Q", "8-K", "earnings", or "" if unknown
    fiscal_year: int | None = None
    # When the reported period ended (for an 8-K, the event date)
    period_end: date | None = None
    page_number: int = 0
    # Every page an expanded result covers (empty for a single chunk).
    page_numbers: list[int] = Field(default_factory=list)
    chunk_type: str = "child"  # always "child" with pseudo-parents; kept for compat
    parent_id: str | None = None
    content_type: str = "text"  # "text", "table", or "mixed"
    # Global child position within its document — used at retrieval time
    # to fetch neighbours with a range filter (vector-DB-native parent
    # expansion), so we don't store separate parent objects.
    sequence_index: int = 0

    @property
    def page_label(self) -> str:
        """Pages to show in a citation: "59", or "58-60" for a wider span."""
        pages = self.page_numbers or [self.page_number]
        first, last = min(pages), max(pages)
        return str(first) if first == last else f"{first}-{last}"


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
    # 0 means "use the configured default" (settings.retrieval_top_k /
    # settings.rerank_top_n). top_k is the number of hybrid-search
    # candidates; top_n is the number of sources returned to the LLM.
    top_k: int = Field(0, ge=0, description="Hybrid search candidates (0 = default)")
    top_n: int = Field(0, ge=0, description="Sources returned (0 = default)")
    company_name: str = ""
    filing_type: str = Field("", description='Only this type, e.g. "10-K" ("" = any)')
    fiscal_year: int = Field(0, ge=0, description="Only this fiscal year (0 = any)")
    period_end_from: date | None = Field(None, description="Only periods ending on or after")
    period_end_to: date | None = Field(None, description="Only periods ending on or before")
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
