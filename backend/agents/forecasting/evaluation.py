from __future__ import annotations

import logging
import math
from collections import defaultdict
from typing import Iterator

import numpy as np
import pandas as pd

from backend.agents.forecasting.model import (
    SeasonalNaiveForecaster,
    _raw_monthly_series,
    _recursive_ml_prediction,
    _split_monthly_series,
    create_evaluation_estimators,
)

logger = logging.getLogger(__name__)
MODEL_NAMES = ("seasonal_naive", "random_forest", "xgboost")


def calculate_metrics(actual: list[float] | np.ndarray, predicted: list[float] | np.ndarray) -> dict[str, float | None]:
    """Calculate MAE, RMSE and WAPE over paired observed values."""
    actual_values = np.asarray(actual, dtype=float)
    predicted_values = np.asarray(predicted, dtype=float)
    if actual_values.shape != predicted_values.shape:
        raise ValueError("actual and predicted values must have the same shape")
    valid = np.isfinite(actual_values) & np.isfinite(predicted_values)
    if not valid.any():
        raise ValueError("At least one finite actual/predicted pair is required")

    errors = actual_values[valid] - predicted_values[valid]
    denominator = float(np.abs(actual_values[valid]).sum())
    return {
        "mae_kg": float(np.abs(errors).mean()),
        "rmse_kg": float(math.sqrt(np.square(errors).mean())),
        "wape": float(np.abs(errors).sum() / denominator) if denominator else None,
    }


def rolling_origin_splits(
    group: pd.DataFrame,
    initial_train_size: int = 36,
    horizon: int = 3,
    step: int = 12,
) -> Iterator[tuple[pd.Series, pd.Series]]:
    """Yield expanding-window folds using the P0 split-before-imputation helper."""
    if initial_train_size < 14:
        raise ValueError("initial_train_size must be at least 14 months")
    if horizon < 1:
        raise ValueError("horizon must be at least one month")
    if step < 1:
        raise ValueError("step must be at least one month")

    monthly = _raw_monthly_series(group)
    if len(monthly) < initial_train_size + horizon:
        raise ValueError(
            f"At least {initial_train_size + horizon} monthly periods are required "
            "for rolling-origin evaluation"
        )

    for test_start in range(initial_train_size, len(monthly) - horizon + 1, step):
        test_end = test_start + horizon
        prefix_end = monthly.index[test_end - 1]
        prefix = group[group["month"] <= prefix_end]
        train, test = _split_monthly_series(prefix, test_size=horizon)
        if len(train) != test_start or len(test) != horizon:
            raise ValueError("P0 split helper returned an unexpected rolling-origin fold size")
        yield train, test


def evaluate_rolling_origin(
    group: pd.DataFrame,
    initial_train_size: int = 36,
    horizon: int = 3,
    step: int = 12,
    seed: int = 42,
) -> list[dict]:
    """Compare Seasonal Naive, Random Forest and XGBoost on expanding windows."""
    folds = list(rolling_origin_splits(group, initial_train_size, horizon, step))
    actual_by_model: dict[str, list[float]] = defaultdict(list)
    predicted_by_model: dict[str, list[float]] = defaultdict(list)
    fold_count = 0

    for train, test in folds:
        if not np.isfinite(test.to_numpy(dtype=float)).any():
            logger.warning(
                "forecast_evaluation_fold_without_observed_targets",
                extra={"test_start": str(test.index.min()), "test_end": str(test.index.max())},
            )
            continue

        model_predictions = {
            "seasonal_naive": SeasonalNaiveForecaster().fit(train).predict(len(test)),
        }
        estimators = create_evaluation_estimators(seed)
        combined = pd.concat([train, test]).reset_index(drop=True)
        for model_name, estimator in estimators.items():
            model_predictions[model_name] = _recursive_ml_prediction(
                combined,
                n_train=len(train),
                n_test=len(test),
                model=estimator,
            )

        actual = test.to_numpy(dtype=float)
        for model_name in MODEL_NAMES:
            predicted = np.asarray(model_predictions[model_name], dtype=float)
            valid = np.isfinite(actual) & np.isfinite(predicted)
            actual_by_model[model_name].extend(actual[valid].tolist())
            predicted_by_model[model_name].extend(predicted[valid].tolist())
        fold_count += 1

    if not fold_count:
        raise ValueError("Rolling-origin evaluation produced no folds with observed targets")

    results = []
    for model_name in MODEL_NAMES:
        metrics = calculate_metrics(actual_by_model[model_name], predicted_by_model[model_name])
        results.append({
            "model": model_name,
            **metrics,
            "n_folds": fold_count,
            "n_predictions": len(actual_by_model[model_name]),
            "seed": seed,
        })

    logger.info(
        "forecast_rolling_origin_completed",
        extra={
            "n_folds": fold_count,
            "n_predictions": len(actual_by_model[MODEL_NAMES[0]]),
            "models": list(MODEL_NAMES),
            "seed": seed,
        },
    )
    return results


def select_best_model_per_series(results: pd.DataFrame) -> pd.DataFrame:
    """Add the WAPE-first selected model to each borough/category model row."""
    required = {"borough", "category", "model", "wape", "mae_kg", "rmse_kg"}
    missing = required - set(results.columns)
    if missing:
        raise ValueError(f"Model comparison results missing columns: {sorted(missing)}")
    if results.empty:
        raise ValueError("Cannot select a model from an empty comparison table")

    output = results.copy()
    output["selected_model"] = ""
    output["is_best_model"] = False
    for _, indices in output.groupby(["borough", "category"], sort=False).groups.items():
        selected_index = min(
            indices,
            key=lambda index: (
                output.at[index, "wape"] if pd.notna(output.at[index, "wape"]) else math.inf,
                output.at[index, "mae_kg"],
                output.at[index, "rmse_kg"],
                output.at[index, "model"],
            ),
        )
        selected_model = str(output.at[selected_index, "model"])
        output.loc[indices, "selected_model"] = selected_model
        output.at[selected_index, "is_best_model"] = True
    return output
