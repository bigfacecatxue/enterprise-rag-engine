from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi.testclient import TestClient

from rag_engine.llm.generator import AnswerGenerator
from rag_engine.main import app
from rag_engine.models.schemas import Chunk, ChunkMetadata


@pytest.fixture(autouse=True)
def no_api_keys(monkeypatch):
    """Tests never reach the real Voyage or Claude APIs with the keys in .env."""
    monkeypatch.setattr("rag_engine.config.settings.voyage_api_key", "")
    monkeypatch.setattr("rag_engine.config.settings.anthropic_api_key", "")


@pytest.fixture
def mock_qdrant():
    mock = AsyncMock()
    mock.get_collections.return_value = AsyncMock(collections=[])
    return mock


@pytest.fixture
def mock_generator():
    """Mock generator that returns a placeholder answer (no API key)."""
    return AnswerGenerator(api_key="")


@pytest.fixture
def client(mock_qdrant, mock_generator):
    with TestClient(app) as c:
        app.state.qdrant = mock_qdrant
        app.state.generator = mock_generator
        yield c


@pytest.fixture
def mock_expander():
    """Mock expander that returns the query unchanged (passthrough)."""
    expander = MagicMock()
    expander.expand.side_effect = lambda q: q
    return expander


@pytest.fixture
def mock_embedder():
    """Mock embedder that returns deterministic vectors."""
    embedder = MagicMock()
    embedder.dense_dim = 384
    embedder.embed_texts.return_value = [[0.1] * 384]
    embedder.embed_sparse.return_value = [{"indices": [1, 2, 3], "values": [0.5, 0.3, 0.1]}]
    embedder.embed_query.return_value = [0.1] * 384
    embedder.embed_query_sparse.return_value = {"indices": [1, 2, 3], "values": [0.5, 0.3, 0.1]}
    return embedder


@pytest.fixture
def sample_chunks():
    """Sample chunks for testing."""
    doc_id = "abc123"
    parent = Chunk(
        id=f"{doc_id}_p_001",
        text="This is a parent chunk with more context about the topic.",
        metadata=ChunkMetadata(
            document_id=doc_id,
            source_file="test.pdf",
            company_name="TestCorp",
            page_number=1,
            chunk_type="parent",
            parent_id=None,
        ),
    )
    child1 = Chunk(
        id=f"{doc_id}_c_001",
        text="This is the first child chunk.",
        metadata=ChunkMetadata(
            document_id=doc_id,
            source_file="test.pdf",
            company_name="TestCorp",
            page_number=1,
            chunk_type="child",
            parent_id=parent.id,
        ),
    )
    child2 = Chunk(
        id=f"{doc_id}_c_002",
        text="This is the second child chunk.",
        metadata=ChunkMetadata(
            document_id=doc_id,
            source_file="test.pdf",
            company_name="TestCorp",
            page_number=1,
            chunk_type="child",
            parent_id=parent.id,
        ),
    )
    return [parent, child1, child2]
