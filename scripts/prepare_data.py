from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.agents.forecasting.data import (
    download_dataset,
    generate_quality_report,
    load_and_normalize,
    write_quality_report,
)
raw_path = ROOT / "data/raw/dsny_monthly_tonnage.csv"
processed_path = ROOT / "data/processed/waste_monthly_long.csv"
quality_report_path = ROOT / "data/quality_report.md"

download_dataset(raw_path)
quality_report = generate_quality_report(raw_path)
write_quality_report(quality_report, quality_report_path)
print(f"Saved data quality report to {quality_report_path}")
data = load_and_normalize(raw_path)
processed_path.parent.mkdir(parents=True, exist_ok=True)
data.to_csv(processed_path, index=False)
print(f"Saved {len(data):,} normalized rows to {processed_path}")
print(data.groupby("waste_type")["quantity_kg"].agg(["count", "min", "median", "max"]))
