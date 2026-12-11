from __future__ import annotations

import math
import logging

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

logger = logging.getLogger(__name__)


class SeasonalNaiveForecaster:
    """Transparent baseline: predict each month from the same month last year.

    Use lag 12 from 13 observations onward; otherwise use the last available
    observation. This is a baseline, not a claim that seasonal naive is the
    final best model.
    """

    def fit(self, series: pd.Series) -> "SeasonalNaiveForecaster":
        values = pd.to_numeric(series, errors="coerce").astype(float)
        if not values.notna().any():
            raise ValueError("Cannot fit forecaster on an empty series")
        if (values.dropna() < 0).any():
            raise ValueError("Waste quantities cannot be negative")
        self.values = values.reset_index(drop=True)
        return self

    def predict(self, horizon: int) -> list[float]:
        if not hasattr(self, "values"):
            raise RuntimeError("Call fit() before predict()")
        if horizon < 1 or horizon > 24:
            raise ValueError("horizon must be between 1 and 24 months")
        history = self.values.tolist()
        predictions: list[float] = []
        for _ in range(horizon):
            seasonal_value = history[-12] if len(history) >= 13 else np.nan
            if not np.isfinite(seasonal_value):
                seasonal_value = next(value for value in reversed(history) if np.isfinite(value))
            value = seasonal_value
            value = max(0.0, float(value))
            predictions.append(value)
            history.append(value)
        return predictions


def evaluate_last_months(series: pd.Series, test_size: int = 12) -> dict[str, float | int | None]:
    """Chronological holdout evaluation; no random train/test split."""
    values = pd.to_numeric(series, errors="coerce").astype(float).reset_index(drop=True)
    if len(values) < 3:
        raise ValueError("At least 3 monthly observations are required")
    n_test = min(test_size, max(1, len(values) // 4), len(values) - 2)
    train = values.iloc[:-n_test].interpolate(limit=2, limit_direction="forward")
    train = train.iloc[train.first_valid_index():] if train.notna().any() else train
    actual = values.iloc[-n_test:]
    predicted = SeasonalNaiveForecaster().fit(train).predict(n_test)
    actual_values = actual.to_numpy(dtype=float)
    valid = np.isfinite(actual_values)
    if not valid.any():
        raise ValueError("Chronological holdout contains no observed values")
    errors = actual_values[valid] - np.asarray(predicted, dtype=float)[valid]
    mae = float(abs(errors).mean())
    denominator = float(abs(actual_values[valid]).sum())
    wape = float(abs(errors).sum() / denominator) if denominator else None
    logger.info(
        "forecast_last_months_evaluated",
        extra={"n_train": len(train), "n_test": int(valid.sum()), "mae_kg": mae},
    )
    return {"n_train": len(train), "n_test": int(valid.sum()), "mae_kg": mae, "wape": wape}


def _raw_monthly_series(group: pd.DataFrame) -> pd.Series:
    if group["month"].duplicated().any():
        series = (
            group.sort_values("month")
            .groupby("month")["quantity_kg"]
            .sum(min_count=1)
            .asfreq("MS")
        )
    else:
        series = group.set_index("month")["quantity_kg"].sort_index().asfreq("MS")
    first_valid = series.first_valid_index()
    return series.loc[first_valid:] if first_valid is not None else series


def _longest_missing_run(series: pd.Series) -> int:
    longest = current = 0
    for is_missing in series.isna().tolist():
        current = current + 1 if is_missing else 0
        longest = max(longest, current)
    return longest


def _prepare_monthly_series(group: pd.DataFrame) -> pd.Series:
    """Prepare a forecast series without treating unknown months as zero."""
    series = _raw_monthly_series(group)
    prepared = pd.to_numeric(
        series.interpolate(limit=2, limit_direction="forward"),
        errors="coerce",
    )
    logger.info(
        "forecast_series_prepared",
        extra={
            "months": len(prepared),
            "missing_months": int(prepared.isna().sum()),
            "interpolation_limit": 2,
            "limit_direction": "forward",
        },
    )
    return prepared


def _split_monthly_series(group: pd.DataFrame, test_size: int) -> tuple[pd.Series, pd.Series]:
    """Split raw monthly data before imputing training observations."""
    series = _raw_monthly_series(group)
    n_test = min(test_size, len(series) - 13)
    if n_test < 1:
        raise ValueError("At least 14 monthly observations are required for model comparison")
    train = series.iloc[:-n_test].interpolate(limit=2, limit_direction="forward")
    test = series.iloc[-n_test:]
    logger.info(
        "forecast_series_split",
        extra={
            "n_train": len(train),
            "n_test": len(test),
            "train_missing_months": int(train.isna().sum()),
            "test_missing_months": int(test.isna().sum()),
        },
    )
    return train, test


def _ml_features(history: list[float], position: int) -> np.ndarray:
    month = position % 12
    valid_history = [value for value in history if np.isfinite(value)]
    fallback = valid_history[-1] if valid_history else 0.0
    lag_1 = history[-1] if history and np.isfinite(history[-1]) else fallback
    lag_12 = history[-12] if len(history) >= 12 and np.isfinite(history[-12]) else fallback
    return np.array([[lag_1, lag_12, month, position]], dtype=float)


def _recursive_ml_prediction(values: pd.Series, n_train: int, n_test: int, model) -> list[float]:
    train_values = values.iloc[:n_train].astype(float).tolist()
    features: list[list[float]] = []
    targets: list[float] = []
    for position in range(12, n_train):
        lag_1 = train_values[position - 1]
        lag_12 = train_values[position - 12]
        target = train_values[position]
        if not np.isfinite([lag_1, lag_12, target]).all():
            continue
        features.append([lag_1, lag_12, position % 12, position])
        targets.append(target)

    if len(features) < 2:
        raise ValueError("At least 14 monthly observations are required for model comparison")

    model.fit(np.asarray(features), np.asarray(targets))
    history = train_values.copy()
    predictions: list[float] = []
    for step in range(n_test):
        position = n_train + step
        prediction = float(model.predict(_ml_features(history, position))[0])
        prediction = max(0.0, prediction)
        predictions.append(prediction)
        history.append(prediction)
    return predictions


def create_evaluation_estimators(seed: int = 42) -> dict[str, object]:
    """Create fresh deterministic tree estimators for rolling-origin folds."""
    try:
        from xgboost import XGBRegressor
    except ImportError as exc:
        raise RuntimeError("XGBoost is not installed; install requirements.txt") from exc

    return {
        "random_forest": RandomForestRegressor(
            n_estimators=100,
            min_samples_leaf=2,
            random_state=seed,
            n_jobs=-1,
        ),
        "xgboost": XGBRegressor(
            n_estimators=100,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            objective="reg:absoluteerror",
            random_state=seed,
            n_jobs=-1,
        ),
    }


def fit_recursive_model(values: pd.Series, model: object) -> object:
    """Fit a recursive lag model on the available monthly training values."""
    train_values = pd.to_numeric(values, errors="coerce").astype(float).tolist()
    features: list[list[float]] = []
    targets: list[float] = []
    for position in range(12, len(train_values)):
        lag_1 = train_values[position - 1]
        lag_12 = train_values[position - 12]
        target = train_values[position]
        if not np.isfinite([lag_1, lag_12, target]).all():
            continue
        features.append([lag_1, lag_12, position % 12, position])
        targets.append(target)
    if len(features) < 2:
        raise ValueError("At least 14 usable monthly observations are required to train an ML model")
    model.fit(np.asarray(features), np.asarray(targets))
    return model


def forecast_pretrained_model(
    values: pd.Series,
    model_name: str,
    model: object,
    horizon: int,
) -> list[float]:
    """Generate predictions without fitting or comparing models at request time."""
    if horizon < 1 or horizon > 24:
        raise ValueError("horizon must be between 1 and 24 months")
    history = pd.to_numeric(values, errors="coerce").astype(float).tolist()
    if not history or not np.isfinite(history).any():
        raise ValueError("No usable monthly values are available for forecasting")
    if model_name == "seasonal_naive":
        if not isinstance(model, SeasonalNaiveForecaster):
            raise TypeError("Persisted seasonal_naive model has an invalid type")
        return model.predict(horizon)
    if model_name not in {"random_forest", "xgboost"}:
        raise ValueError(f"Unsupported persisted model: {model_name}")

    predictions: list[float] = []
    for step in range(horizon):
        prediction = float(model.predict(_ml_features(history, len(history)))[0])
        prediction = max(0.0, prediction)
        predictions.append(prediction)
        history.append(prediction)
    return predictions


def _metrics(actual: np.ndarray, predicted: list[float]) -> dict[str, float | None]:
    predicted_array = np.asarray(predicted, dtype=float)
    valid = np.isfinite(actual) & np.isfinite(predicted_array)
    if not valid.any():
        raise ValueError("Holdout contains no observed values for evaluation")
    errors = actual[valid] - predicted_array[valid]
    absolute_error = float(np.abs(errors).sum())
    denominator = float(np.abs(actual[valid]).sum())
    return {
        "mae_kg": float(np.abs(errors).mean()),
        "wape": float(absolute_error / denominator) if denominator else None,
    }


def evaluate_model_comparison(group: pd.DataFrame, test_size: int = 12) -> dict:
    """Compare three regressors with a chronological holdout on future months."""
    train, test = _split_monthly_series(group, test_size)
    series = pd.concat([train, test])
    values = series.reset_index(drop=True)
    n_train = len(train)
    n_test = len(test)
    actual = test.to_numpy(dtype=float)

    seasonal_predictions = SeasonalNaiveForecaster().fit(train).predict(n_test)
    random_forest = RandomForestRegressor(
        n_estimators=300,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1,
    )
    rf_predictions = _recursive_ml_prediction(values, n_train, n_test, random_forest)

    try:
        from xgboost import XGBRegressor
    except ImportError as exc:
        raise RuntimeError("XGBoost is not installed; install requirements.txt") from exc

    xgboost = XGBRegressor(
        n_estimators=300,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="reg:absoluteerror",
        random_state=42,
        n_jobs=-1,
    )
    xgb_predictions = _recursive_ml_prediction(values, n_train, n_test, xgboost)

    models = {
        "seasonal_naive": {**_metrics(actual, seasonal_predictions), "predictions": seasonal_predictions},
        "random_forest": {**_metrics(actual, rf_predictions), "predictions": rf_predictions},
        "xgboost": {**_metrics(actual, xgb_predictions), "predictions": xgb_predictions},
    }
    winner = min(models, key=lambda name: (models[name]["wape"] if models[name]["wape"] is not None else math.inf,
                                           models[name]["mae_kg"]))
    logger.info(
        "forecast_models_compared",
        extra={"n_train": n_train, "n_test": n_test, "selected_model": winner},
    )
    return {
        "n_train": n_train,
        "n_test": n_test,
        "holdout_start": series.index[n_train].strftime("%Y-%m-%d"),
        "holdout_end": series.index[-1].strftime("%Y-%m-%d"),
        "models": models,
        "selected_model": winner,
    }


def forecast_selected_group(group: pd.DataFrame, model_name: str, horizon: int = 3) -> pd.DataFrame:
    series = _prepare_monthly_series(group)
    values = series.reset_index(drop=True)

    if model_name == "random_forest":
        model = RandomForestRegressor(n_estimators=300, min_samples_leaf=2, random_state=42, n_jobs=-1)
        predicted = _recursive_ml_prediction(values, len(values), horizon, model)
    elif model_name == "xgboost":
        try:
            from xgboost import XGBRegressor
        except ImportError as exc:
            raise RuntimeError("XGBoost is not installed; install requirements.txt") from exc
        model = XGBRegressor(
            n_estimators=300,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            objective="reg:absoluteerror",
            random_state=42,
            n_jobs=-1,
        )
        predicted = _recursive_ml_prediction(values, len(values), horizon, model)
    else:
        predicted = SeasonalNaiveForecaster().fit(values).predict(horizon)

    dates = pd.date_range(series.index.max() + pd.offsets.MonthBegin(1), periods=horizon, freq="MS")
    return pd.DataFrame({"month": dates, "predicted_kg": predicted})


def forecast_group(group: pd.DataFrame, horizon: int = 3) -> pd.DataFrame:
    series = _prepare_monthly_series(group)
    model = SeasonalNaiveForecaster().fit(series)
    last_month = series.index.max()
    dates = pd.date_range(last_month + pd.offsets.MonthBegin(1), periods=horizon, freq="MS")
    return pd.DataFrame({"month": dates, "predicted_kg": model.predict(horizon)})
