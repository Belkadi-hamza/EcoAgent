from __future__ import annotations

import time

import pytest
from fastapi.testclient import TestClient

from backend.main import app


@pytest.fixture(scope="module")
def circularity_client():
    with TestClient(app) as client:
        yield client


def _all_flows() -> dict[str, float]:
    return {
        "recycled": 10,
        "composted": 10,
        "incinerated_with_energy": 10,
        "incinerated_without_energy": 10,
        "landfilled": 10,
        "disposed": 10,
        "unknown": 10,
    }


def test_evaluate_complete_input(circularity_client: TestClient):
    response = circularity_client.post(
        "/v1/circularity/evaluate",
        json={"period": "2024-01", "flows_kg": _all_flows()},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["data_quality"] == "complete"
    assert body["metrics"]["total_kg"] == 70


def test_evaluate_partial_input(circularity_client: TestClient):
    response = circularity_client.post(
        "/v1/circularity/evaluate",
        json={
            "period": "2024-01",
            "flows_kg": {"recycled": 3, "landfilled": 7},
        },
    )

    assert response.status_code == 200
    assert response.json()["data_quality"] == "partial"


def test_evaluate_rejects_zero_total(circularity_client: TestClient):
    response = circularity_client.post(
        "/v1/circularity/evaluate",
        json={
            "period": "2024-01",
            "flows_kg": {"recycled": 0, "landfilled": 0},
        },
    )

    assert response.status_code == 422


def test_evaluate_rejects_negative_flow(circularity_client: TestClient):
    response = circularity_client.post(
        "/v1/circularity/evaluate",
        json={
            "period": "2024-01",
            "flows_kg": {"recycled": -1, "landfilled": 2},
        },
    )

    assert response.status_code == 422


def test_evaluate_rejects_missing_required_flow(circularity_client: TestClient):
    response = circularity_client.post(
        "/v1/circularity/evaluate",
        json={"period": "2024-01", "flows_kg": {"landfilled": 2}},
    )

    assert response.status_code == 422


def test_health_ready(circularity_client: TestClient):
    response = circularity_client.get("/v1/circularity/health")

    assert response.status_code == 200
    assert response.json()["status"] == "ready"
    assert response.json()["schema_version"] == "1.0"
    assert set(response.json()["thresholds"]) == {
        "recycling",
        "landfill",
        "recovery",
    }


def test_thresholds_endpoint(circularity_client: TestClient):
    response = circularity_client.get("/v1/circularity/thresholds")

    assert response.status_code == 200
    assert response.json() == {
        "recycling": 0.2,
        "landfill": 0.6,
        "recovery": 0.3,
    }


def test_evaluate_latency_under_100ms(circularity_client: TestClient):
    started = time.perf_counter()
    response = circularity_client.post(
        "/v1/circularity/evaluate",
        headers={"X-Request-ID": "circularity-latency-test"},
        json={
            "period": "2024-01",
            "flows_kg": {
                "recycled": 3000,
                "composted": 1000,
                "landfilled": 5000,
                "incinerated_with_energy": 1000,
            },
        },
    )
    elapsed_seconds = time.perf_counter() - started

    assert response.status_code == 200
    assert elapsed_seconds < 0.1
