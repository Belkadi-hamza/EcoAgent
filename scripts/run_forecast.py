from pathlib import Path
import argparse
import logging
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.agents.forecasting.service import predict_waste

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
parser = argparse.ArgumentParser()
scope = parser.add_mutually_exclusive_group(required=True)
scope.add_argument("--area-id", help="Example: Manhattan_101")
scope.add_argument("--borough", help="Borough name, for example BROOKLYN")
parser.add_argument(
    "--waste-type",
    "--waste_type",
    required=True,
    choices=["refuse", "paper", "mgp", "organics"],
)
parser.add_argument("--horizon", type=int, default=3)
args = parser.parse_args()
data = pd.read_csv(ROOT / "data/processed/waste_monthly_long.csv", parse_dates=["month"])
area_id = args.area_id if args.area_id else args.borough.strip().title()
print(predict_waste(data, area_id, args.waste_type, args.horizon))
