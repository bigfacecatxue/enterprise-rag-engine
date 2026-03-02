from io import BytesIO
from unittest.mock import AsyncMock, patch


def test_ingest_rejects_non_pdf(client):
    """Should reject non-PDF files with 400."""
    response = client.post(
        "/ingest/",
        files={"file": ("document.txt", BytesIO(b"hello"), "text/plain")},
    )
    assert response.status_code == 400
    assert "PDF" in response.json()["detail"]


@patch("rag_engine.api.routes.ingest.ingest_pdf", new_callable=AsyncMock)
def test_ingest_success(mock_ingest, client):
    """Should successfully ingest a PDF and return document info."""
    mock_ingest.return_value = ("doc123", 10)

    pdf_content = b"%PDF-1.4 fake content"
    response = client.post(
        "/ingest/",
        files={"file": ("report.pdf", BytesIO(pdf_content), "application/pdf")},
        data={"company_name": "TestCorp"},
    )

    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "success"
    assert data["document_id"] == "doc123"
    assert data["chunks_created"] == 10


@patch("rag_engine.api.routes.ingest.ingest_pdf", new_callable=AsyncMock)
def test_ingest_without_company_name(mock_ingest, client):
    """Should work without company_name."""
    mock_ingest.return_value = ("doc456", 5)

    response = client.post(
        "/ingest/",
        files={"file": ("report.pdf", BytesIO(b"%PDF-1.4"), "application/pdf")},
    )

    assert response.status_code == 200
    assert response.json()["document_id"] == "doc456"
