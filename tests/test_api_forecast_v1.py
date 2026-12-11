import json
import pickle
import time
from datetime import datetime, timedelta, timezone

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from backend.agents.forecasting.model import SeasonalNaiveForecaster
from backend.api import forecast as forecast_api
from backend.main import app


@pytest.fixture
def forecast_client(tmp_path, monkeypatch):
    data_path = tmp_path / "waste_monthly_long.csv"
    model_root = tmp_path / "models"
    months = pd.date_range("2020-01-01", periods=60, freq="MS")
    rows = []
    for borough in ("Brooklyn", "Manhattan", "Queens"):
        for index, month in enumerate(months):
            rows.append({
                "month": month,
                "borough": borough,
                "communitydistrict": 1,
                "area_id": f"{borough}_1",
                "waste_type": "refuse",
                "quantity_kg": float(1000 + index * 10),
                "is_partial_aggregate": False,
                "data_provenance": "public_nyc_dsny",
            })
    pd.DataFrame(rows).to_csv(data_path, index=False)
    monkeypatch.setattr(forecast_api, "DATA_PATH", data_path)
    monkeypatch.setattr(forecast_api, "MODEL_ROOT", model_root)

    series = pd.Series([float(1000 + index * 10) for index in range(len(months))])
    model = SeasonalNaiveForecaster().fit(series)
    model_comparison = {
        "n_train": 36,
        "n_test": 12,
        "holdout_start": "2023-01-01",
        "holdout_end": "2023-12-01",
        "models": {
            name: {"mae_kg": 10.0, "wape": 0.01, "predictions": []}
            for name in ("seasonal_naive", "random_forest", "xgboost")
        },
        "selected_model": "seasonal_naive",
    }

    def persist_model(borough: str, trained_at: datetime):
        model_dir = model_root / borough / "refuse"
        model_dir.mkdir(parents=True, exist_ok=True)
        metadata = {
            "borough": borough,
            "waste_type": "refuse",
            "model_used": "seasonal_naive",
            "trained_at": trained_at.isoformat(),
            "data_through": "2024-12-01",
            "n_training_months": len(months),
            "seed": 42,
            "model_comparison": model_comparison,
        }
        with (model_dir / "model.pkl").open("wb") as file:
            pickle.dump({"model": model, "metadata": metadata}, file)
        (model_dir / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")

    now = datetime.now(timezone.utc)
    persist_model("Brooklyn", now)
    persist_model("Manhattan", now - timedelta(days=91))
    with TestClient(app) as client:
        yield client


def test_v1_forecast_serves_cached_model_and_request_id(forecast_client, caplog):
    import logging

    caplog.set_level(logging.INFO, logger="backend.api.forecast")
    started = time.perf_counter()
    response = forecast_client.post(
        "/v1/forecast",
        headers={"x-request-id": "smoke-request-1"},
        json={"area_id": "Brooklyn", "waste_type": "refuse", "horizon": 3},
    )
    latency_ms = (time.perf_counter() - started) * 1000

    assert response.status_code == 200
    assert response.json()["model_used"] == "seasonal_naive"
    assert response.json()["forecast_level"] == "borough"
    assert len(response.json()["predictions"]) == 3
    assert latency_ms < 500
    log_record = next(
        record for record in caplog.records
        if record.getMessage() == "forecast_v1_request_completed"
    )
    assert log_record.request_id == "smoke-request-1"
    assert log_record.borough == "Brooklyn"
    assert log_record.waste_type == "refuse"
    assert log_record.model_used == "seasonal_naive"
    assert log_record.data_quality == "ok"
    assert log_record.latency_ms < 500


def test_v1_district_request_uses_borough_model_with_fallback_quality(forecast_client):
    response = forecast_client.post(
        "/v1/forecast",
        json={"area_id": "Brooklyn_1", "waste_type": "refuse", "horizon": 3},
    )

    assert response.status_code == 200
    assert response.json()["data_quality"] == "fallback"
    assert response.json()["forecast_level"] == "borough"
    assert response.json()["forecast_area_id"] == "Brooklyn"


def test_models_endpoint_reports_loaded_models(forecast_client):
    response = forecast_client.get("/v1/forecast/models")

    assert response.status_code == 200
    assert response.json()["count"] == 2
    assert {row["status"] for row in response.json()["models"]} == {"ready", "stale"}


def test_health_endpoint_reports_ready_stale_and_missing(forecast_client):
    response = forecast_client.get("/v1/forecast/health")

    assert response.status_code == 200
    statuses = {
        (row["borough"], row["waste_type"]): row["status"]
        for row in response.json()["models"]
    }
    assert statuses[("Brooklyn", "refuse")] == "ready"
    assert statuses[("Manhattan", "refuse")] == "stale"
    assert statuses[("Queens", "refuse")] == "missing"


def test_missing_model_returns_404(forecast_client):
    response = forecast_client.post(
        "/v1/forecast",
        json={"area_id": "Queens", "waste_type": "refuse", "horizon": 3},
    )

    assert response.status_code == 404


def test_stale_model_returns_409(forecast_client):
    response = forecast_client.post(
        "/v1/forecast",
        json={"area_id": "Manhattan", "waste_type": "refuse", "horizon": 3},
    )

    assert response.status_code == 409


def test_missing_runtime_data_returns_503(forecast_client, monkeypatch):
    monkeypatch.setattr(forecast_api, "DATA_PATH", forecast_api.DATA_PATH.parent / "missing.csv")
    with TestClient(app) as client:
        response = client.post(
            "/v1/forecast",
            json={"area_id": "Brooklyn", "waste_type": "refuse", "horizon": 3},
        )

    assert response.status_code == 503


def test_inference_timeout_returns_503(forecast_client, monkeypatch):
    def slow_inference(*args, **kwargs):
        time.sleep(0.1)
        raise AssertionError("Timed-out inference should not be awaited")

    monkeypatch.setattr(forecast_api, "INFERENCE_TIMEOUT_SECONDS", 0.01)
    monkeypatch.setattr(forecast_api, "predict_with_pretrained_model", slow_inference)
    response = forecast_client.post(
        "/v1/forecast",
        json={"area_id": "Brooklyn", "waste_type": "refuse", "horizon": 3},
    )

    assert response.status_code == 503
    assert "timeout" in response.json()["detail"].lower()


def test_inference_failure_returns_503(forecast_client, monkeypatch):
    def failing_inference(*args, **kwargs):
        raise RuntimeError("model backend unavailable")

    monkeypatch.setattr(forecast_api, "predict_with_pretrained_model", failing_inference)
    response = forecast_client.post(
        "/v1/forecast",
        json={"area_id": "Brooklyn", "waste_type": "refuse", "horizon": 3},
    )

    assert response.status_code == 503


def test_legacy_endpoint_remains_available_and_deprecated(forecast_client, monkeypatch):
    expected = {
        "agent": "forecasting_generation",
        "area_id": "Brooklyn_1",
        "waste_type": "refuse",
        "unit": "kg",
        "frequency": "monthly",
        "horizon_months": 3,
        "predictions": [{"month": "2025-01-01", "predicted_kg": 1.0}] * 3,
        "evaluation": {"n_train": 20, "n_test": 3, "mae_kg": 1.0, "wape": 0.1},
        "model_comparison": {
            "n_train": 20,
            "n_test": 3,
            "holdout_start": "2024-10-01",
            "holdout_end": "2024-12-01",
            "models": {
                name: {"mae_kg": 1.0, "wape": 0.1, "predictions": [1.0] * 3}
                for name in ("seasonal_naive", "random_forest", "xgboost")
            },
            "selected_model": "seasonal_naive",
        },
        "selected_model": "seasonal_naive",
        "model": "seasonal_naive",
        "model_used": "seasonal_naive",
        "provenance": "public_nyc_dsny",
        "limitations": [],
    }
    monkeypatch.setattr(forecast_api, "predict_waste", lambda *args, **kwargs: expected)

    response = forecast_client.post(
        "/agents/forecast",
        json={"area_id": "Brooklyn_1", "waste_type": "refuse", "horizon": 3},
    )

    assert response.status_code == 200
    assert response.headers["deprecation"] == "true"
    assert "/v1/forecast" in response.headers["link"]
