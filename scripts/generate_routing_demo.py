from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.agents.routing.geo import CASABLANCA_BBOX
from backend.agents.routing.synthetic import generate_synthetic_request

logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate a reproducible synthetic routing request.")
    parser.add_argument("--n-points", type=int, default=50)
    parser.add_argument("--n-vehicles", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, default=Path("data/synthetic/routing_demo.json"))
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )
    output_path = args.out if args.out.is_absolute() else ROOT / args.out
    try:
        request = generate_synthetic_request(
            n_points=args.n_points,
            n_vehicles=args.n_vehicles,
            seed=args.seed,
        )
    except ValueError as exc:
        parser.error(str(exc))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(request.model_dump_json(indent=2) + "\n", encoding="utf-8")
    logger.info(
        "synthetic_routing_demo_written",
        extra={
            "n_points": len(request.points),
            "n_vehicles": len(request.vehicles),
            "seed": args.seed,
            "bbox": CASABLANCA_BBOX,
            "out_path": str(output_path),
        },
    )
    print(f"Wrote {len(request.points)} synthetic points to {output_path}")


if __name__ == "__main__":
    main()
