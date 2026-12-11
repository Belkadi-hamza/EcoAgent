import pandas as pd
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from backend.api import forecast as forecast_api
from backend.agents.forecasting.data import load_and_normalize
from backend.agents.forecasting.model import (
    SeasonalNaiveForecaster,
    _split_monthly_series,
    evaluate_last_months,
    evaluate_model_comparison,
    forecast_group,
)
from backend.schemas.agents import WasteForecastOutput


def test_seasonal_naive_uses_same_month_last_year():
    model = SeasonalNaiveForecaster().fit(pd.Series(range(1, 25)))
    assert model.predict(2) == [13.0, 14.0]


def test_short_series_falls_back_to_last_observation():
    model = SeasonalNaiveForecaster().fit(pd.Series([10, 12, 14]))
    assert model.predict(2) == [14.0, 14.0]


def test_rejects_negative_values():
    with pytest.raises(ValueError):
        SeasonalNaiveForecaster().fit(pd.Series([10, -1, 3]))


def test_chronological_evaluation_returns_metrics():
    metrics = evaluate_last_months(pd.Series(range(1, 25)), test_size=4)
    assert metrics["n_train"] == 20
    assert metrics["n_test"] == 4
    assert metrics["mae_kg"] >= 0


def test_model_comparison_has_chronological_holdout_and_three_models():
    df = pd.DataFrame({
        "month": pd.date_range("2020-01-01", periods=36, freq="MS"),
        "quantity_kg": [1000.0 + (i % 12) * 50 for i in range(36)],
    })
    result = evaluate_model_comparison(df, test_size=12)
    assert result["n_train"] == 24
    assert result["n_test"] == 12
    assert set(result["models"]) == {"seasonal_naive", "random_forest", "xgboost"}


def test_missing_source_value_is_not_normalized_to_zero(tmp_path):
    csv_path = tmp_path / "source.csv"
    pd.DataFrame([{
        "month": "2024 / 01",
        "borough": "Test",
        "communitydistrict": 1,
        "refusetonscollected": 1,
        "papertonscollected": None,
        "mgptonscollected": 1,
        "resorganicstons": None,
        "schoolorganictons": None,
        "leavesorganictons": None,
        "xmastreetons": None,
        "otherorganicstons": None,
    }]).to_csv(csv_path, index=False)

    result = load_and_normalize(csv_path)
    paper = result[result["waste_type"] == "paper"]
    assert paper["quantity_kg"].isna().all()


def test_forecast_dates_follow_last_observation():
    df = pd.DataFrame({
        "month": pd.date_range("2023-01-01", periods=24, freq="MS"),
        "quantity_kg": [100 + i for i in range(24)],
    })
    result = forecast_group(df, horizon=2)
    assert result["month"].dt.strftime("%Y-%m-%d").tolist() == ["2025-01-01", "2025-02-01"]


def test_no_leakage_interpolation():
    base = pd.DataFrame({
        "month": pd.date_range("2020-01-01", periods=24, freq="MS"),
        "quantity_kg": [float(value) for value in range(1, 25)],
    })
    changed_test = base.copy()
    changed_test.loc[20, "quantity_kg"] = float("nan")

    train_a, test_a = _split_monthly_series(base, test_size=4)
    train_b, test_b = _split_monthly_series(changed_test, test_size=4)

    assert train_a.equals(train_b)
    assert SeasonalNaiveForecaster().fit(train_a).predict(2) == (
        SeasonalNaiveForecaster().fit(train_b).predict(2)
    )
    assert test_b.isna().any()


def test_api_handles_gappy_series(tmp_path, monkeypatch):
    app = FastAPI()
    app.include_router(forecast_api.router)
    client = TestClient(app)
    values = [float(100 + index) for index in range(48)]
    values[16:19] = [float("nan")] * 3
    data_path = tmp_path / "gappy.csv"
    district_rows = pd.DataFrame({
        "month": pd.date_range("2020-01-01", periods=48, freq="MS"),
        "borough": "Brooklyn",
        "communitydistrict": 1,
        "area_id": "Brooklyn_1",
        "waste_type": "refuse",
        "quantity_kg": values,
        "data_provenance": "public_nyc_dsny",
        "is_partial_aggregate": False,
    })
    long_gap_rows = district_rows.copy()
    long_gap_rows["communitydistrict"] = 2
    long_gap_rows["area_id"] = "Brooklyn_2"
    long_gap_rows["quantity_kg"] = [float(200 + index) for index in range(48)]
    long_gap_rows.loc[long_gap_rows.index[16:25], "quantity_kg"] = float("nan")
    pd.concat([district_rows, long_gap_rows]).to_csv(data_path, index=False)
    monkeypatch.setattr(forecast_api, "DATA_PATH", data_path)

    response = client.post(
        "/agents/forecast",
        json={"area_id": "Brooklyn_1", "waste_type": "refuse", "horizon": 2},
    )

    assert response.status_code == 200
    assert response.json()["data_quality"] == "interpolated"
    assert response.json()["n_missing_months"] == 3

    fallback_response = client.post(
        "/agents/forecast",
        json={"area_id": "Brooklyn_2", "waste_type": "refuse", "horizon": 2},
    )

    assert fallback_response.status_code == 200
    assert fallback_response.json()["data_quality"] == "fallback"
    assert fallback_response.json()["forecast_level"] == "borough"


def test_organics_partial_flag(tmp_path):
    csv_path = tmp_path / "organics.csv"
    pd.DataFrame([{
        "month": "2024 / 01",
        "borough": "Brooklyn",
        "communitydistrict": 1,
        "refusetonscollected": 1,
        "papertonscollected": 1,
        "mgptonscollected": 1,
        "resorganicstons": 2,
        "schoolorganictons": None,
        "leavesorganictons": 1,
        "xmastreetons": None,
        "otherorganicstons": 1,
    }]).to_csv(csv_path, index=False)

    result = load_and_normalize(csv_path)
    organics = result[result["waste_type"] == "organics"].iloc[0]

    assert bool(organics["is_partial_aggregate"])
    assert organics["quantity_kg"] == pytest.approx(4 * 907.18474)


def test_forecast_response_schema():
    response = WasteForecastOutput.model_validate({
        "agent": "forecasting_generation",
        "area_id": "Brooklyn_1",
        "waste_type": "refuse",
        "unit": "kg",
        "frequency": "monthly",
        "horizon_months": 1,
        "predictions": [{"month": "2024-01-01", "predicted_kg": 100.0}],
        "evaluation": {"n_train": 20, "n_test": 4, "mae_kg": 1.0, "wape": 0.01},
        "model_comparison": {
            "n_train": 20,
            "n_test": 4,
            "holdout_start": "2023-09-01",
            "holdout_end": "2023-12-01",
            "models": {
                name: {"mae_kg": 1.0, "wape": 0.01, "predictions": [100.0] * 4}
                for name in ("seasonal_naive", "random_forest", "xgboost")
            },
            "selected_model": "seasonal_naive",
        },
        "selected_model": "seasonal_naive",
        "model": "seasonal_naive",
        "model_used": "seasonal_naive",
        "provenance": "public_nyc_dsny",
        "limitations": [],
    })

    assert response.data_quality == "ok"
    assert response.n_missing_months == 0
    assert response.schema_version == "1.0"


def test_boundary_12_13_observations():
    twelve = SeasonalNaiveForecaster().fit(pd.Series(range(12)))
    thirteen = SeasonalNaiveForecaster().fit(pd.Series(range(13)))

    assert twelve.predict(1) == [11.0]
    assert thirteen.predict(1) == [1.0]
