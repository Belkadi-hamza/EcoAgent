import pandas as pd
import pytest

from backend.agents.forecasting import evaluation
from backend.agents.forecasting.evaluation import (
    calculate_metrics,
    rolling_origin_splits,
    select_best_model_per_series,
)


def test_wape_calculation():
    metrics = calculate_metrics([100.0, 200.0], [90.0, 240.0])

    assert metrics["wape"] == pytest.approx(50 / 300)
    assert metrics["mae_kg"] == pytest.approx(25.0)
    assert metrics["rmse_kg"] == pytest.approx(((10**2 + 40**2) / 2) ** 0.5)


def test_rolling_origin_no_shuffle(monkeypatch):
    group = pd.DataFrame({
        "month": pd.date_range("2020-01-01", periods=63, freq="MS"),
        "quantity_kg": [float(value) for value in range(100, 163)],
    })
    original_split = evaluation._split_monthly_series
    split_calls = []

    def tracked_split(prefix, test_size):
        split_calls.append(prefix["month"].max())
        return original_split(prefix, test_size)

    monkeypatch.setattr(evaluation, "_split_monthly_series", tracked_split)
    folds = list(rolling_origin_splits(group, initial_train_size=24, horizon=3, step=12))

    assert len(folds) == 4
    assert len(split_calls) == len(folds)
    assert split_calls == sorted(split_calls)
    for train, test in folds:
        assert train.index.max() < test.index.min()
    assert [len(train) for train, _ in folds] == [24, 36, 48, 60]


def test_best_model_per_series():
    results = pd.DataFrame([
        {"borough": "Brooklyn", "category": "refuse", "model": "seasonal_naive", "wape": 0.2, "mae_kg": 20, "rmse_kg": 25},
        {"borough": "Brooklyn", "category": "refuse", "model": "random_forest", "wape": 0.15, "mae_kg": 18, "rmse_kg": 22},
        {"borough": "Brooklyn", "category": "refuse", "model": "xgboost", "wape": 0.17, "mae_kg": 19, "rmse_kg": 23},
        {"borough": "Queens", "category": "paper", "model": "seasonal_naive", "wape": 0.1, "mae_kg": 10, "rmse_kg": 12},
        {"borough": "Queens", "category": "paper", "model": "random_forest", "wape": 0.14, "mae_kg": 11, "rmse_kg": 13},
    ])

    selected = select_best_model_per_series(results)

    brooklyn = selected[selected["borough"] == "Brooklyn"]
    queens = selected[selected["borough"] == "Queens"]
    assert brooklyn["selected_model"].unique().tolist() == ["random_forest"]
    assert queens["selected_model"].unique().tolist() == ["seasonal_naive"]
    assert selected["is_best_model"].sum() == 2
