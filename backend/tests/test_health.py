def test_health_endpoint(client):
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert data["qdrant"] == "connected"


def test_health_qdrant_disconnected(client, mock_qdrant):
    mock_qdrant.get_collections.side_effect = Exception("Connection refused")
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "degraded"
    assert data["qdrant"] == "disconnected"
