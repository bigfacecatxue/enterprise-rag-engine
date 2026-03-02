from unittest.mock import AsyncMock, patch

from rag_engine.models.schemas import ChunkMetadata, QueryResponse, SearchResult


@patch("rag_engine.api.routes.query.retrieve", new_callable=AsyncMock)
def test_query_success(mock_retrieve, client):
    """Should return QueryResponse with answer and sources."""
    mock_retrieve.return_value = QueryResponse(
        answer="The revenue was $1B.",
        sources=[
            SearchResult(
                chunk_id="c1",
                text="The revenue was $1B.",
                score=0.95,
                metadata=ChunkMetadata(
                    document_id="doc1",
                    source_file="10k.pdf",
                    company_name="TestCorp",
                    page_number=42,
                ),
            )
        ],
    )

    response = client.post("/query/", json={"query": "What was the revenue?"})

    assert response.status_code == 200
    data = response.json()
    assert data["answer"] == "The revenue was $1B."
    assert len(data["sources"]) == 1
    assert data["sources"][0]["chunk_id"] == "c1"


@patch("rag_engine.api.routes.query.retrieve", new_callable=AsyncMock)
def test_query_no_results(mock_retrieve, client):
    """Should handle no results gracefully."""
    mock_retrieve.return_value = QueryResponse(
        answer="No results found.",
        sources=[],
    )

    response = client.post("/query/", json={"query": "Unknown question"})

    assert response.status_code == 200
    data = response.json()
    assert data["answer"] == "No results found."
    assert data["sources"] == []


@patch("rag_engine.api.routes.query.retrieve", new_callable=AsyncMock)
def test_query_with_company_filter(mock_retrieve, client):
    """Should pass company_name to retrieve."""
    mock_retrieve.return_value = QueryResponse(answer="Answer.", sources=[])

    client.post(
        "/query/",
        json={"query": "Revenue?", "company_name": "ACME", "collection": "my_docs"},
    )

    call_kwargs = mock_retrieve.call_args.kwargs
    assert call_kwargs["company_name"] == "ACME"
    assert call_kwargs["collection_name"] == "my_docs"
