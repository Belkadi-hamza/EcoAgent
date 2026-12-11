from fastapi.testclient import TestClient

from backend.main import app

client = TestClient(app)


def test_health_endpoint() -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_forecast_endpoint_returns_valid_payload() -> None:
    response = client.post("/agents/forecast", json={
        "area_id": "Bronx_1",
        "waste_type": "refuse",
        "horizon": 3,
    })
    assert response.status_code == 200
    body = response.json()
    assert body["unit"] == "kg"
    assert body["frequency"] == "monthly"
    assert len(body["predictions"]) == 3
    assert body["selected_model"] in {"seasonal_naive", "random_forest", "xgboost"}


def test_forecast_endpoint_rejects_unknown_area() -> None:
    response = client.post("/agents/forecast", json={
        "area_id": "Unknown_999",
        "waste_type": "refuse",
        "horizon": 3,
    })
    assert response.status_code == 404
    assert "Zone inconnue" in response.json()["detail"]
    assert "Bronx_1" in response.json()["detail"]


def test_forecast_endpoint_rejects_invalid_horizon() -> None:
    response = client.post("/agents/forecast", json={
        "area_id": "Bronx_1",
        "waste_type": "refuse",
        "horizon": 25,
    })
    assert response.status_code == 422
