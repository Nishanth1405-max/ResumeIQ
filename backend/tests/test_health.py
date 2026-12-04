"""Unit tests for the health-check endpoint."""

from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_health_check_returns_200():
    """The health endpoint should return HTTP 200."""
    response = client.get("/api/v1/health")
    assert response.status_code == 200


def test_health_check_returns_healthy_status():
    """The health endpoint should report a healthy status."""
    response = client.get("/api/v1/health")
    data = response.json()
    assert data["status"] == "healthy"
    assert "service" in data
    assert "version" in data