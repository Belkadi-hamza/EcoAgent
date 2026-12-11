from __future__ import annotations

import logging
from pathlib import Path
import pandas as pd
import requests

logger = logging.getLogger(__name__)

DATASET_ID = "ebb7-mvp5"
DATASET_PAGE = "https://data.cityofnewyork.us/City-Government/DSNY-Monthly-Tonnage-Data/ebb7-mvp5"
API_URL = "https://data.cityofnewyork.us/resource/ebb7-mvp5.csv"

# MGP = metal, glass and plastic combined in the source dataset.
ORGANIC_COLUMNS = [
    "resorganicstons",
    "schoolorganictons",
    "leavesorganictons",
    "xmastreetons",
    "otherorganicstons",
]
STREAM_COLUMNS = {
    "refuse": "refusetonscollected",
    "paper": "papertonscollected",
    "mgp": "mgptonscollected",
}


def download_dataset(destination: str | Path, limit: int = 100_000) -> Path:
    """Download the official NYC DSNY monthly tonnage CSV."""
    path = Path(destination)
    path.parent.mkdir(parents=True, exist_ok=True)
    response = requests.get(
        API_URL,
        params={"$limit": limit, "$order": "month ASC"},
        timeout=90,
    )
    response.raise_for_status()
    path.write_bytes(response.content)
    logger.info(
        "forecast_dataset_downloaded",
        extra={"dataset_id": DATASET_ID, "destination": str(path), "bytes": len(response.content)},
    )
    return path


def load_and_normalize(csv_path: str | Path) -> pd.DataFrame:
    """Return one row per month, district and waste stream, in kilograms."""
    logger.info("forecast_data_normalization_started", extra={"source_path": str(csv_path)})
    raw = pd.read_csv(csv_path)
    raw.columns = [str(c).strip().lower() for c in raw.columns]

    required = {"month", "borough", "communitydistrict", *STREAM_COLUMNS.values(), *ORGANIC_COLUMNS}
    missing = sorted(required - set(raw.columns))
    if missing:
        logger.error("forecast_dataset_schema_invalid", extra={"missing_columns": missing})
        raise ValueError(f"Dataset schema changed; missing columns: {missing}")

    raw["month"] = pd.to_datetime(raw["month"], format="%Y / %m", errors="coerce").dt.to_period("M").dt.to_timestamp()
    raw = raw.dropna(subset=["month", "borough", "communitydistrict"]).copy()
    raw["area_id"] = raw["borough"].astype(str).str.strip() + "_" + raw["communitydistrict"].astype(str).str.strip()

    for col in [*STREAM_COLUMNS.values(), *ORGANIC_COLUMNS]:
        raw[col] = pd.to_numeric(raw[col], errors="coerce").clip(lower=0)

    organic_missing = raw[ORGANIC_COLUMNS].isna()
    raw["is_partial_aggregate"] = organic_missing.any(axis=1) & raw[ORGANIC_COLUMNS].notna().any(axis=1)
    raw["organics"] = raw[ORGANIC_COLUMNS].sum(axis=1, min_count=1)
    long = raw.melt(
        id_vars=["month", "borough", "communitydistrict", "area_id", "is_partial_aggregate"],
        value_vars=list(STREAM_COLUMNS.values()) + ["organics"],
        var_name="source_stream",
        value_name="tons",
    )
    reverse = {v: k for k, v in STREAM_COLUMNS.items()}
    reverse["organics"] = "organics"
    long["waste_type"] = long["source_stream"].map(reverse)
    long.loc[long["waste_type"] != "organics", "is_partial_aggregate"] = False
    # Dataset values are US short tons; convert to kg (1 short ton = 907.18474 kg).
    long["quantity_kg"] = long["tons"] * 907.18474

    result = (
        long.groupby(["month", "borough", "communitydistrict", "area_id", "waste_type"], as_index=False)
        .agg(
            quantity_kg=("quantity_kg", lambda values: values.sum(min_count=1)),
            is_partial_aggregate=("is_partial_aggregate", "any"),
        )
        .sort_values(["area_id", "waste_type", "month"])
        .reset_index(drop=True)
    )
    result["data_provenance"] = "public_nyc_dsny"
    logger.info(
        "forecast_data_normalization_completed",
        extra={
            "source_path": str(csv_path),
            "rows": len(result),
            "missing_quantities": int(result["quantity_kg"].isna().sum()),
            "partial_organic_aggregates": int(result["is_partial_aggregate"].sum()),
        },
    )
    return result


def generate_quality_report(csv_path: str | Path) -> dict:
    """Build a quality report without changing or filling source values."""
    raw = pd.read_csv(csv_path)
    raw.columns = [str(column).strip().lower() for column in raw.columns]

    numeric_columns = [*STREAM_COLUMNS.values(), *ORGANIC_COLUMNS]
    numeric = raw[numeric_columns].apply(pd.to_numeric, errors="coerce")
    parsed_month = pd.to_datetime(raw["month"], format="%Y / %m", errors="coerce")

    if "borough" in raw and "communitydistrict" in raw:
        zones = sorted(set((raw["borough"].astype(str).str.strip() + "_" + raw["communitydistrict"].astype(str).str.strip()).tolist()))
    else:
        zones = []

    report = {
        "source_rows": len(raw),
        "source_columns": raw.columns.tolist(),
        "missing_values": raw.isna().sum().to_dict(),
        "missing_numeric_values": numeric.isna().sum().to_dict(),
        "partial_organic_aggregate_rows": int(
            (numeric[ORGANIC_COLUMNS].isna().any(axis=1) & numeric[ORGANIC_COLUMNS].notna().any(axis=1)).sum()
        ),
        "negative_numeric_values": (numeric < 0).sum().to_dict(),
        "zero_numeric_values": (numeric == 0).sum().to_dict(),
        "invalid_month_values": int(parsed_month.isna().sum()),
        "period_start": parsed_month.min().strftime("%Y-%m") if parsed_month.notna().any() else None,
        "period_end": parsed_month.max().strftime("%Y-%m") if parsed_month.notna().any() else None,
        "unit": "US short tons in source; kilograms after normalization (1 ton = 907.18474 kg)",
        "frequency": "monthly",
        "available_zones": zones,
        "available_waste_types": [*STREAM_COLUMNS.keys(), "organics"],
        "duplicate_month_zone_keys": int(raw.duplicated(["month", "borough", "communitydistrict"]).sum()) if {"month", "borough", "communitydistrict"}.issubset(raw.columns) else None,
        "missing_values_remain_missing": True,
    }
    logger.info(
        "forecast_quality_report_generated",
        extra={
            "source_rows": report["source_rows"],
            "invalid_month_values": report["invalid_month_values"],
            "partial_organic_aggregate_rows": report["partial_organic_aggregate_rows"],
        },
    )
    return report


def write_quality_report(report: dict, destination: str | Path) -> Path:
    """Write the quality report as Markdown."""
    path = Path(destination)
    path.parent.mkdir(parents=True, exist_ok=True)

    missing = report["missing_numeric_values"]
    negative = report["negative_numeric_values"]
    zero = report["zero_numeric_values"]
    lines = [
        "# Rapport de qualité des données",
        "",
        "## Périmètre",
        "- Source: DSNY Monthly Tonnage Data (New York City)",
        "- Limitation: ces données concernent New York, pas Casablanca",
        f"- Nombre de lignes brutes: {report['source_rows']:,}",
        f"- Période: {report['period_start']} à {report['period_end']}",
        f"- Fréquence: {report['frequency']}",
        f"- Unités: {report['unit']}",
        "",
        "## Valeurs manquantes",
        "Les valeurs manquantes de la source ne sont pas remplacées par zéro.",
        "",
        "| Colonne | NaN dans la source | Valeurs négatives | Valeurs égales à zéro |",
        "|---|---:|---:|---:|",
    ]
    for column in report["source_columns"]:
        normalized = str(column).strip().lower()
        if normalized in missing:
            lines.append(f"| `{normalized}` | {missing.get(normalized, 0):,} | {negative.get(normalized, 0):,} | {zero.get(normalized, 0):,} |")

    lines.extend([
        "",
        "## Cohérence",
        f"- Mois invalides après conversion: {report['invalid_month_values']:,}",
        f"- Doublons mois-borough-district: {report['duplicate_month_zone_keys']:,}",
        f"- Zones disponibles: {len(report['available_zones']):,}",
        f"- Types disponibles: {', '.join(report['available_waste_types'])}",
        f"- Lignes organiques avec sous-catégories partielles: {report['partial_organic_aggregate_rows']:,}",
        "",
        "Les premiers identifiants de zone disponibles:",
        "",
    ])
    for zone in report["available_zones"][:20]:
        lines.append(f"- `{zone}`")

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    logger.info("forecast_quality_report_written", extra={"destination": str(path)})
    return path
