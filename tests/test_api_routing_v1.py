import time

import pytest
from fastapi.testclient import TestClient

from backend.agents.routing.synthetic import generate_synthetic_request
from backend.agents.routing.service import optimize_routes
from backend.main import app


@pytest.fixture(scope="module")
def routing_client():
    with TestClient(app) as client:
        yield client


def _request_body(n_points: int = 50, n_vehicles: int = 3) -> dict:
    request = generate_synthetic_request(
        n_points=n_points,
        n_vehicles=n_vehicles,
        seed=42,
    )
    return request.model_dump(mode="json")


def test_optimize_synthetic_50_points(routing_client):
    response = routing_client.post(
        "/v1/routing/optimize",
        headers={"x-request-id": "routing-api-test"},
        json=_request_body(),
    )

    assert response.status_code == 200
    result = response.json()
    assert result["partial"] is False
    assert result["unassigned_points"] == []
    assert sum(len(route["steps"]) for route in result["routes"]) == 50


def test_optimize_infeasible_partial(routing_client):
    response = routing_client.post(
        "/v1/routing/optimize",
        json=_request_body(n_points=500, n_vehicles=3),
    )

    assert response.status_code == 200
    result = response.json()
    assert result["partial"] is True
    assert result["unassigned_points"]
    assert result["message"].startswith("Infeasible:")
    assert "available vehicle capacity" in result["message"]
    assert "search budget" not in result["message"]


def test_infeasible_returns_empty_routes(routing_client):
    response = routing_client.post("/v1/routing/demo?n_points=500")

    assert response.status_code == 200
    body = response.json()
    assert body["routes"] == []
    assert len(body["unassigned_points"]) == 500
    assert body["total_distance_km"] == 0
    assert body["partial"] is True
    assert body["schema_version"] == "1.1"


def test_optimize_rejects_unknown_strictness_field(routing_client):
    body = _request_body(n_points=100, n_vehicles=1)
    body["vehicles"][0]["capacity_kg"] = 500
    body["allow_infeasible"] = False

    response = routing_client.post("/v1/routing/optimize", json=body)

    assert response.status_code == 422


def test_optimize_timeout_best_effort_returns_200(routing_client, monkeypatch):
    import backend.agents.routing.service as routing_service

    monkeypatch.setattr(routing_service, "SOLVER_TIME_LIMIT_MS", 1)
    response = routing_client.post(
        "/v1/routing/optimize",
        json=_request_body(n_points=30, n_vehicles=2),
    )

    assert response.status_code == 200
    assert response.json()["partial"] is True


def test_optimize_malformed_body_returns_422(routing_client):
    response = routing_client.post(
        "/v1/routing/optimize",
        json={"data_source": "synthetic"},
    )

    assert response.status_code == 422


def test_health_ready(routing_client):
    response = routing_client.get("/v1/routing/health")

    assert response.status_code == 200
    assert response.json() == {
        "status": "ready",
        "ortools_version": "9.15.6755",
        "solver": "cvrp_guided_local_search",
    }


def test_demo_endpoint(routing_client):
    response = routing_client.post("/v1/routing/demo?n_points=20")

    assert response.status_code == 200
    result = response.json()
    assert result["routes"]
    assert result["data_source"] == "synthetic"
    assert all(route["is_synthetic"] is True for route in result["routes"])


def test_latency_under_5s(routing_client):
    started_at = time.perf_counter()
    response = routing_client.post(
        "/v1/routing/optimize",
        json=_request_body(),
    )
    elapsed_seconds = time.perf_counter() - started_at

    assert response.status_code == 200
    assert elapsed_seconds < 5.0


def test_schema_version_present(routing_client):
    response = routing_client.post(
        "/v1/routing/optimize",
        json=_request_body(n_points=5, n_vehicles=1),
    )

    assert response.status_code == 200
    result = response.json()
    assert result["schema_version"] == "1.1"
    assert all(route["schema_version"] == "1.1" for route in result["routes"])


def test_pydantic_default_version(routing_client):
    request = generate_synthetic_request()
    response = optimize_routes(request)

    assert response.schema_version == "1.1"
    api_response = routing_client.post("/v1/routing/demo")
    assert api_response.status_code == 200
    assert api_response.json()["schema_version"] == "1.1"
