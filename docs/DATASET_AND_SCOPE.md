# Agent 1 — Prévisionniste-Génération

## Dataset de démarrage

NYC Open Data — DSNY Monthly Tonnage Data (`ebb7-mvp5`):
https://data.cityofnewyork.us/City-Government/DSNY-Monthly-Tonnage-Data/ebb7-mvp5

Official dataset: monthly collected tonnage by borough and community district. The source has refuse, paper, MGP and organic subcategories. MGP means metal, glass and plastic combined; do not label it plastic-only.

## Scope of this first iteration

- Forecast frequency: monthly.
- Forecast granularity: area/district × waste stream.
- Horizon: 1–3 months initially (code permits up to 24).
- Unit: kilograms, converted from US short tons (907.18474 kg per short ton).
- Baseline: seasonal naive (same month in previous year) from 13 monthly observations; otherwise use the last available observation.
- Evaluation: chronological holdout, MAE and WAPE. No random split.
- Source provenance is retained as `public_nyc_dsny`.

## Critical limitation

This is NYC collection data, not Casablanca data. Collected tonnage is only a proxy for generated waste. It is suitable to validate the forecasting pipeline and demonstrate a working baseline, but it does not justify claims about Casablanca. For a Casablanca deployment, replace or supplement it with municipal/contractor weighbridge records, collection logs by zone and date, and locally collected data. Synthetic records must be explicitly marked and must not be mixed into evaluation data as if they were real observations.

## Data pipeline

1. `./.venv311/bin/python scripts/prepare_data.py` downloads and normalizes source data.
2. `./.venv311/bin/python scripts/run_forecast.py --area-id Manhattan_101 --waste-type refuse --horizon 3` runs a forecast.
   `./.venv311/bin/python scripts/run_forecast.py --borough BROOKLYN --waste_type refuse` requests a borough-level forecast.
3. `./.venv311/bin/python scripts/compare_models.py` compares Seasonal Naive, Random Forest and XGBoost by borough/category.
4. `./.venv311/bin/python -m pytest -q` runs unit tests.

Confirm actual area IDs from `data/processed/waste_monthly_long.csv`; the example may need adjustment to the exact district coding returned by the source.

## Missing-month policy

- Missing source values are never converted to zero. At most two consecutive missing training values are interpolated forward; unresolved shorter gaps remain missing and are excluded from evaluation metrics.
- Backtests split chronologically before interpolation. Holdout values are not used to prepare training data.
- A district series with a gap longer than six consecutive months falls back to its borough, then NYC-wide data if needed. If the selected aggregate still has a long historical gap, only the latest continuous segment is used; responses identify the forecast level and report `data_quality="fallback"`.
- Responses report `data_quality` (`ok`, `interpolated`, or `fallback`), the requested series' missing-month count, and whether organic totals include incomplete source subcategories. Organic partial sums are not presented as complete aggregates.

## Model comparison protocol

- `scripts/compare_models.py` produces `data/processed/model_comparison.csv` with one row per model and borough/category, using seed 42, 100-tree Random Forest/XGBoost ensembles, a 36-month initial training window, 3-month forecast horizons and 12-month rolling-origin steps.
- Every origin uses the shared `_split_monthly_series` helper: split chronologically first, then interpolate training values forward only. Test values are not used in training or imputation.
- MAE, RMSE and WAPE are pooled across observed holdout predictions. Best model is selected by lowest WAPE, with MAE/RMSE as tie-breakers; no model is forced to beat Seasonal Naive.
- Partial organic borough-months are counted in the CSV. Their values remain the source's partial sums, so organic comparison metrics must be interpreted with this quality limitation.
- On the processed dataset used for this run, the selected model beats Seasonal Naive in WAPE on 17/20 borough/category series (85%), exceeding the 60% acceptance threshold. This result is tied to the current dataset and evaluation protocol, not a guarantee of future performance.
