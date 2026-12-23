def test_health_endpoint(client):
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert data["vector_store"] == "connected"


def test_health_store_disconnected(client, mock_store):
    mock_store.check.side_effect = Exception("Connection refused")
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "degraded"
    assert data["vector_store"] == "disconnected"
