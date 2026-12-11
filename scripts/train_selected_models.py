from __future__ import annotations

import json
import logging
import pickle
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.agents.forecasting.model import (
    SeasonalNaiveForecaster,
    _prepare_monthly_series,
    create_evaluation_estimators,
    fit_recursive_model,
)

DATA_PATH = ROOT / "data/processed/waste_monthly_long.csv"
COMPARISON_PATH = ROOT / "data/processed/model_comparison.csv"
MODEL_ROOT = ROOT / "models"
SEED = 42
INITIAL_TRAIN_SIZE = 36
logger = logging.getLogger(__name__)


def _monthly_borough_series(group: pd.DataFrame) -> pd.DataFrame:
    monthly = (
        group.groupby("month", as_index=False)
        .agg(
            quantity_kg=("quantity_kg", lambda values: values.sum(min_count=1)),
            is_partial_aggregate=("is_partial_aggregate", "any"),
        )
        .sort_values("month")
    )
    return monthly


def _comparison_metadata(
    comparison: pd.DataFrame,
    series: pd.Series,
    selected_model: str,
) -> dict:
    rows = comparison.set_index("model")
    models = {
        model_name: {
            "mae_kg": float(rows.loc[model_name, "mae_kg"]),
            "wape": None if pd.isna(rows.loc[model_name, "wape"]) else float(rows.loc[model_name, "wape"]),
            "predictions": [],
        }
        for model_name in ("seasonal_naive", "random_forest", "xgboost")
    }
    n_predictions = int(rows.loc[selected_model, "n_predictions"])
    first_holdout_index = min(INITIAL_TRAIN_SIZE, len(series) - 1)
    return {
        "n_train": first_holdout_index,
        "n_test": n_predictions,
        "holdout_start": series.index[first_holdout_index].strftime("%Y-%m-%d"),
        "holdout_end": series.index[-1].strftime("%Y-%m-%d"),
        "models": models,
        "selected_model": selected_model,
    }


def train_selected_models() -> list[Path]:
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Processed forecasting data is missing: {DATA_PATH}")
    if not COMPARISON_PATH.exists():
        raise FileNotFoundError(
            f"Model comparison is missing: {COMPARISON_PATH}. "
            "Run `python scripts/compare_models.py` first."
        )

    data = pd.read_csv(DATA_PATH, parse_dates=["month"])
    comparison = pd.read_csv(COMPARISON_PATH)
    required_comparison = {
        "borough", "category", "model", "mae_kg", "rmse_kg", "wape",
        "n_folds", "n_predictions", "selected_model", "is_best_model",
    }
    missing = required_comparison - set(comparison.columns)
    if missing:
        raise ValueError(f"Model comparison file is missing columns: {sorted(missing)}")
    if "is_partial_aggregate" not in data:
        data["is_partial_aggregate"] = False

    selected_rows = comparison[comparison["is_best_model"].astype(str).str.lower() == "true"]
    if selected_rows.empty:
        raise ValueError("Model comparison contains no selected models")

    created: list[Path] = []
    for selected in selected_rows.to_dict(orient="records"):
        borough = str(selected["borough"])
        waste_type = str(selected["category"])
        model_name = str(selected["model"])
        source = data[
            (data["borough"].astype(str) == borough)
            & (data["waste_type"].astype(str) == waste_type)
        ].copy()
        if source.empty:
            raise ValueError(f"No training data for {borough}/{waste_type}")

        monthly = _monthly_borough_series(source)
        series_frame = monthly.rename(columns={"quantity_kg": "quantity_kg"})
        series = _prepare_monthly_series(series_frame)
        if not series.notna().any():
            raise ValueError(f"No usable observations for {borough}/{waste_type}")

        if model_name == "seasonal_naive":
            fitted_model = SeasonalNaiveForecaster().fit(series)
        else:
            estimators = create_evaluation_estimators(SEED)
            fitted_model = fit_recursive_model(series, estimators[model_name])

        comparison_rows = comparison[
            (comparison["borough"].astype(str) == borough)
            & (comparison["category"].astype(str) == waste_type)
        ]
        metadata = {
            "borough": borough,
            "waste_type": waste_type,
            "model_used": model_name,
            "trained_at": datetime.now(timezone.utc).isoformat(),
            "data_through": series.index.max().date().isoformat(),
            "n_training_months": len(series),
            "seed": SEED,
            "model_comparison": _comparison_metadata(comparison_rows, series, model_name),
        }
        model_dir = MODEL_ROOT / borough / waste_type
        model_dir.mkdir(parents=True, exist_ok=True)
        model_path = model_dir / "model.pkl"
        metadata_path = model_dir / "metadata.json"
        temporary_model_path = model_dir / "model.pkl.tmp"
        temporary_metadata_path = model_dir / "metadata.json.tmp"
        with temporary_model_path.open("wb") as file:
            pickle.dump({"model": fitted_model, "metadata": metadata}, file, protocol=pickle.HIGHEST_PROTOCOL)
        temporary_metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        temporary_model_path.replace(model_path)
        temporary_metadata_path.replace(metadata_path)
        created.append(model_path)
        logger.info(
            "forecast_selected_model_trained",
            extra={"borough": borough, "waste_type": waste_type, "model_used": model_name},
        )
    return created


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )
    paths = train_selected_models()
    print(f"Persisted {len(paths)} selected models under {MODEL_ROOT}")


if __name__ == "__main__":
    main()
