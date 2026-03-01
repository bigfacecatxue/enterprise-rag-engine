from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient

from rag_engine.main import app


@pytest.fixture
def mock_qdrant():
    mock = AsyncMock()
    mock.get_collections.return_value = AsyncMock(collections=[])
    return mock


@pytest.fixture
def client(mock_qdrant):
    with TestClient(app) as c:
        app.state.qdrant = mock_qdrant
        yield c
