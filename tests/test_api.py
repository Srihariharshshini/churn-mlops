from fastapi.testclient import TestClient

from churn.api import app


def test_api_schema_documents_service():
    client = TestClient(app)
    assert "/predict" in client.get("/openapi.json").json()["paths"]


def test_prediction_without_api_key_is_rejected(monkeypatch):
    monkeypatch.setenv("CHURN_API_KEY", "lab-test-token")
    client = TestClient(app)
    response = client.post("/predict", json={"customers": []})
    assert response.status_code == 401
