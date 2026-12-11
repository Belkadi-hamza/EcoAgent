from __future__ import annotations

import logging

import pandas as pd
from backend.agents.forecasting.model import (
    _longest_missing_run,
    _raw_monthly_series,
    evaluate_last_months,
    evaluate_model_comparison,
    forecast_selected_group,
)

logger = logging.getLogger(__name__)
MAX_CONSECUTIVE_GAP_MONTHS = 6


def _aggregate_source(data: pd.DataFrame, area_id: str) -> pd.DataFrame:
    source = data.copy()
    if "is_partial_aggregate" not in source:
        source["is_partial_aggregate"] = False
    monthly = (
        source.groupby("month", as_index=False)
        .agg(
            quantity_kg=("quantity_kg", lambda values: values.sum(min_count=1)),
            is_partial_aggregate=("is_partial_aggregate", "any"),
        )
        .sort_values("month")
    )
    monthly["area_id"] = area_id
    return monthly


def _latest_contiguous_segment(source: pd.DataFrame) -> pd.DataFrame:
    series = _raw_monthly_series(source)
    start = series.first_valid_index()
    missing_run = 0
    for month, value in series.items():
        missing_run = missing_run + 1 if pd.isna(value) else 0
        if missing_run > MAX_CONSECUTIVE_GAP_MONTHS:
            later_valid = series.loc[month:].first_valid_index()
            if later_valid is None:
                raise ValueError("No observed months remain after the latest long data gap")
            start = later_valid
            missing_run = 0
    if start is None:
        raise ValueError("No observed monthly values are available for forecasting")
    return source[source["month"] >= start].copy()


def _source_profile(source: pd.DataFrame) -> tuple[pd.Series, int, int]:
    series = _raw_monthly_series(source)
    return series, int(series.isna().sum()), _longest_missing_run(series)


def predict_waste(
    data: pd.DataFrame,
    area_id: str,
    waste_type: str,
    horizon_months: int = 3,
) -> dict:
    logger.info(
        "forecast_request_started",
        extra={"area_id": area_id, "waste_type": waste_type, "horizon_months": horizon_months},
    )
    area_mask = data["area_id"].astype(str) == area_id
    subset = data[area_mask & (data["waste_type"] == waste_type)].copy()
    requested_level = "district"
    requested_source_id = area_id
    if subset.empty and "borough" in data:
        borough_match = data["borough"].astype(str).str.casefold() == area_id.strip().casefold()
        subset = data[borough_match & (data["waste_type"] == waste_type)].copy()
        if not subset.empty:
            requested_level = "borough"
            requested_source_id = str(subset["borough"].iloc[0])

    if subset.empty and area_id.strip().casefold() in {"nyc", "city", "new york city"}:
        subset = data[data["waste_type"] == waste_type].copy()
        if not subset.empty:
            requested_level = "city"
            requested_source_id = "NYC"
    if subset.empty:
        logger.warning(
            "forecast_source_unavailable",
            extra={"area_id": area_id, "waste_type": waste_type},
        )
        raise ValueError(f"No observations for area_id={area_id!r}, waste_type={waste_type!r}")

    subset = subset.sort_values("month")
    if requested_level == "district":
        borough = str(subset["borough"].iloc[0]) if "borough" in subset else None
        _, n_missing_months, longest_gap = _source_profile(subset)
    else:
        borough = requested_source_id if requested_level == "borough" else None
        _, n_missing_months, longest_gap = _source_profile(_aggregate_source(subset, requested_source_id))

    forecast_level = requested_level
    forecast_area_id = requested_source_id
    fallback_used = False
    if longest_gap > MAX_CONSECUTIVE_GAP_MONTHS:
        fallback_used = True
        aggregate_longest_gap = longest_gap
        if requested_level == "district" and borough is not None:
            borough_data = data[
                (data["borough"].astype(str) == borough) & (data["waste_type"] == waste_type)
            ].copy()
            if not borough_data.empty:
                subset = _aggregate_source(borough_data, borough)
                forecast_level = "borough"
                forecast_area_id = borough
                _, _, aggregate_longest_gap = _source_profile(subset)
            else:
                aggregate_longest_gap = MAX_CONSECUTIVE_GAP_MONTHS + 1
        if aggregate_longest_gap > MAX_CONSECUTIVE_GAP_MONTHS and forecast_level != "city":
            subset = _aggregate_source(data[data["waste_type"] == waste_type].copy(), "NYC")
            forecast_level = "city"
            forecast_area_id = "NYC"
            _, _, aggregate_longest_gap = _source_profile(subset)

        if aggregate_longest_gap > MAX_CONSECUTIVE_GAP_MONTHS:
            subset = _latest_contiguous_segment(subset)

    subset = subset.sort_values("month")
    final_series, _, final_longest_gap = _source_profile(subset)
    if final_longest_gap > MAX_CONSECUTIVE_GAP_MONTHS:
        logger.error(
            "forecast_no_usable_aggregate",
            extra={
                "area_id": area_id,
                "forecast_level": forecast_level,
                "longest_gap_months": final_longest_gap,
            },
        )
        raise ValueError(
            f"No usable {forecast_level}-level series; latest gap exceeds "
            f"{MAX_CONSECUTIVE_GAP_MONTHS} consecutive months"
        )
    if len(final_series) < 14:
        logger.error(
            "forecast_insufficient_history",
            extra={"area_id": area_id, "forecast_level": forecast_level, "months": len(final_series)},
        )
        raise ValueError("At least 14 monthly observations are required for forecasting")

    partial_column = subset.get("is_partial_aggregate", pd.Series(False, index=subset.index))
    is_partial_aggregate = bool(partial_column.fillna(False).astype(bool).any())
    metrics = evaluate_last_months(final_series)
    comparison = evaluate_model_comparison(subset, test_size=12)
    predictions = forecast_selected_group(subset, comparison["selected_model"], horizon=horizon_months)
    data_quality = (
        "fallback"
        if fallback_used
        else "interpolated"
        if n_missing_months > 0
        else "ok"
    )
    logger.info(
        "forecast_source_selected",
        extra={
            "requested_area_id": area_id,
            "forecast_level": forecast_level,
            "forecast_area_id": forecast_area_id,
            "data_quality": data_quality,
            "n_missing_months": n_missing_months,
            "is_partial_aggregate": is_partial_aggregate,
        },
    )
    logger.info(
        "forecast_request_completed",
        extra={"area_id": area_id, "forecast_level": forecast_level, "prediction_count": len(predictions)},
    )
    return {
        "agent": "forecasting_generation",
        "area_id": area_id,
        "waste_type": waste_type,
        "unit": "kg",
        "frequency": "monthly",
        "horizon_months": horizon_months,
        "predictions": [
            {"month": row.month.date().isoformat(), "predicted_kg": round(float(row.predicted_kg), 2)}
            for row in predictions.itertuples(index=False)
        ],
        "evaluation": metrics,
        "model_comparison": comparison,
        "selected_model": comparison["selected_model"],
        "model": comparison["selected_model"],
        "model_used": comparison["selected_model"],
        "provenance": "public_nyc_dsny",
        "data_quality": data_quality,
        "n_missing_months": n_missing_months,
        "schema_version": "1.0",
        "forecast_level": forecast_level,
        "forecast_area_id": forecast_area_id,
        "is_partial_aggregate": is_partial_aggregate,
        "limitations": [
            "Dataset concerns New York City, not Casablanca.",
            "MGP combines metal, glass and plastic; it is not plastic-only.",
            "Monthly collection tonnage is a proxy for generated waste, not a direct measurement of total generation.",
            "Long gaps trigger borough/city fallback; historical gaps beyond the latest continuous segment are excluded.",
            "Organic totals may be partial when one or more source subcategories are missing.",
        ],
    }
