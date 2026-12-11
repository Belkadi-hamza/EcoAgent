from __future__ import annotations

import logging
import math
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.agents.forecasting.evaluation import evaluate_rolling_origin, select_best_model_per_series
from backend.schemas.agents import ModelComparisonResult

SEED = 42
INITIAL_TRAIN_SIZE = 36
FORECAST_HORIZON = 3
ROLLING_STEP = 12
INPUT_PATH = ROOT / "data/processed/waste_monthly_long.csv"
OUTPUT_PATH = ROOT / "data/processed/model_comparison.csv"
logger = logging.getLogger(__name__)


def build_comparison_table(data: pd.DataFrame) -> pd.DataFrame:
    """Evaluate every borough/category aggregate with chronological folds."""
    required = {"month", "borough", "waste_type", "quantity_kg"}
    missing_columns = required - set(data.columns)
    if missing_columns:
        raise ValueError(f"Processed data missing columns: {sorted(missing_columns)}")

    source = data.copy()
    if "is_partial_aggregate" not in source:
        source["is_partial_aggregate"] = False

    rows = []
    for (borough, category), group in source.groupby(["borough", "waste_type"], sort=True):
        monthly = (
            group.groupby("month", as_index=False)
            .agg(
                quantity_kg=("quantity_kg", lambda values: values.sum(min_count=1)),
                is_partial_aggregate=("is_partial_aggregate", "any"),
            )
            .sort_values("month")
        )
        partial_months = int(monthly["is_partial_aggregate"].sum())
        metrics = evaluate_rolling_origin(
            monthly,
            initial_train_size=INITIAL_TRAIN_SIZE,
            horizon=FORECAST_HORIZON,
            step=ROLLING_STEP,
            seed=SEED,
        )
        for result in metrics:
            rows.append({
                "borough": str(borough),
                "category": str(category),
                **result,
                "partial_aggregate_months": partial_months,
            })

    return select_best_model_per_series(pd.DataFrame(rows))


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )
    random.seed(SEED)
    np.random.seed(SEED)
    if not INPUT_PATH.exists():
        raise FileNotFoundError(f"Processed forecasting data is missing: {INPUT_PATH}")

    logger.info(
        "forecast_model_comparison_started",
        extra={
            "input_path": str(INPUT_PATH),
            "seed": SEED,
            "initial_train_size": INITIAL_TRAIN_SIZE,
            "horizon": FORECAST_HORIZON,
            "step": ROLLING_STEP,
        },
    )
    data = pd.read_csv(INPUT_PATH, parse_dates=["month"])
    results = build_comparison_table(data)
    records = results.to_dict(orient="records")
    validated = [ModelComparisonResult.model_validate(record) for record in records]
    pd.DataFrame([result.model_dump() for result in validated]).to_csv(OUTPUT_PATH, index=False)

    winners = results[results["is_best_model"]].copy()
    baseline = results[results["model"] == "seasonal_naive"].set_index(["borough", "category"])
    comparisons = winners.set_index(["borough", "category"]).join(
        baseline[["wape"]].rename(columns={"wape": "seasonal_naive_wape"}),
    )
    beats_baseline = (
        comparisons["wape"].notna()
        & comparisons["seasonal_naive_wape"].notna()
        & (comparisons["wape"] < comparisons["seasonal_naive_wape"])
    )
    total_series = len(comparisons)
    improved_series = int(beats_baseline.sum())
    improvement_rate = improved_series / total_series if total_series else 0.0
    required_series = math.ceil(total_series * 0.60)

    print(f"Saved {len(results)} model rows for {total_series} borough/category series to {OUTPUT_PATH}")
    print(
        f"Best model beats SeasonalNaive in WAPE on {improved_series}/{total_series} series "
        f"({improvement_rate:.1%}); acceptance threshold: {required_series}/{total_series} (60%)."
    )
    if improved_series < required_series:
        print(
            "Acceptance threshold not met. Model selection remains metric-driven; no model is forced. "
            "Interpret results cautiously because DSNY borough aggregates include gaps and "
            "flagged partial organic months."
        )
    logger.info(
        "forecast_model_comparison_written",
        extra={
            "output_path": str(OUTPUT_PATH),
            "series_count": total_series,
            "best_beats_baseline_count": improved_series,
            "acceptance_threshold_met": improved_series >= required_series,
        },
    )


if __name__ == "__main__":
    main()
