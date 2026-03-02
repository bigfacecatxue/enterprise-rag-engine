"""Ingest endpoint: accepts PDF uploads."""

import tempfile
from pathlib import Path

from fastapi import APIRouter, HTTPException, Request, UploadFile

from rag_engine.ingestion.pipeline import ingest_pdf
from rag_engine.models.schemas import IngestResponse

router = APIRouter(prefix="/ingest", tags=["ingest"])


@router.post("/", response_model=IngestResponse)
async def ingest(
    request: Request,
    file: UploadFile,
    company_name: str = "",
) -> IngestResponse:
    """Ingest a PDF file: parse → chunk → embed → store in Qdrant."""
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are accepted.")

    # Write to temp file
    suffix = Path(file.filename).suffix
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        content = await file.read()
        tmp.write(content)
        tmp_path = tmp.name

    try:
        client = request.app.state.qdrant
        embedder = getattr(request.app.state, "embedder", None)
        document_id, chunks_created = await ingest_pdf(
            client=client,
            file_path=tmp_path,
            company_name=company_name,
            embedder=embedder,
        )
    finally:
        Path(tmp_path).unlink(missing_ok=True)

    return IngestResponse(
        status="success",
        document_id=document_id,
        chunks_created=chunks_created,
    )
