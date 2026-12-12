"""Download and prepare the TACO crop dataset without training a model."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DEFAULT_CROP_DIR = ROOT / "data" / "processed" / "taco_crops"
DEFAULT_DATASET_DIR = ROOT / "data" / "external" / "taco"
# TACO has only eight Food waste annotations total, so organic is not trainable
# or independently evaluable with the required source-grouped split.
EXPECTED_CATEGORIES: tuple[str, ...] = (
    "glass",
    "paper",
    "cardboard",
    "plastic",
    "metal",
    "trash",
    "unknown",
)

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)


def prepare_taco(
    *,
    min_area_px: int = 1024,
    seed: int = 42,
    out_dir: Path = DEFAULT_CROP_DIR,
    dataset_dir: Path = DEFAULT_DATASET_DIR,
    dry_run: bool = False,
    subset_available: bool = False,
) -> dict[str, Any]:
    """Prepare TACO crops, source-grouped splits, and structured progress summaries."""
    if dry_run:
        logger.info(
            json.dumps(
                {
                    "event": "taco_prepare_dry_run",
                    "dataset_dir": str(dataset_dir),
                    "out_dir": str(out_dir),
                    "min_area_px": min_area_px,
                    "seed": seed,
                    "subset_available": subset_available,
                    "n_images_input": 0,
                    "n_crops_extracted": 0,
                    "n_crops_skipped_small": 0,
                    "n_per_category": {},
                    "split_sizes": {},
                    "download_started": False,
                }
            )
        )
        return {"download_started": False}

    from scripts.download_taco import download_taco

    from backend.agents.classification.data import (
        extract_crops,
        load_taco_annotations,
        split_train_val_test,
    )

    download_result = download_taco(
        dataset_dir,
        only_available_images=subset_available,
    )
    annotation_path = dataset_dir / "annotations.json"
    annotations = load_taco_annotations(annotation_path)
    if subset_available:
        available_ids = {
            entry["image_id"]
            for entry in json.loads(
                (dataset_dir / "download_manifest.json").read_text(encoding="utf-8")
            )["images"]
        }
        annotations["images"] = [
            image
            for image in annotations.get("images", [])
            if image["id"] in available_ids
        ]
        annotations["annotations"] = [
            annotation
            for annotation in annotations.get("annotations", [])
            if annotation.get("image_id") in available_ids
        ]
    crops_manifest = extract_crops(
        annotations,
        images_dir=dataset_dir,
        output_dir=out_dir,
        min_area_px=min_area_px,
        seed=seed,
        manifest_path=ROOT / "data" / "processed" / "taco_crops_manifest.json",
    )
    insufficient = {
        category: crops_manifest.n_per_category.get(category, 0)
        for category in EXPECTED_CATEGORIES
        if crops_manifest.n_per_category.get(category, 0) < 10
    }
    if insufficient:
        raise ValueError(
            "Trainable TACO crop categories need at least 10 examples before splitting: "
            f"{insufficient}"
        )

    split_manifest = split_train_val_test(
        crops_manifest,
        seed=seed,
        output_dir=ROOT / "data" / "processed",
    )
    (ROOT / "data" / "processed" / "taco_prepared_source_image_count.txt").write_text(
        f"{download_result['n_images']}\n",
        encoding="utf-8",
    )
    summary = {
        "event": "taco_prepare_complete",
        "n_images_input": len(annotations.get("images", [])),
        "n_crops_extracted": crops_manifest.n_total,
        "n_crops_skipped_small": crops_manifest.n_skipped_small,
        "n_per_category": crops_manifest.n_per_category,
        "split_sizes": {
            name: getattr(split_manifest, name).n_total
            for name in ("train", "val", "test")
        },
        "seed": seed,
        "min_area_px": min_area_px,
        "crop_output_dir": str(out_dir),
        "is_subset": subset_available,
        "n_images_in_annotations": download_result["n_images_in_annotations"],
    }
    logger.info(json.dumps(summary))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--min-area-px", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_CROP_DIR)
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET_DIR)
    parser.add_argument(
        "--subset-available",
        action="store_true",
        help="Prepare only images already downloaded, preserving their source-image splits.",
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="Log planned work without downloading."
    )
    args = parser.parse_args()
    prepare_taco(
        min_area_px=args.min_area_px,
        seed=args.seed,
        out_dir=args.out_dir,
        dataset_dir=args.dataset_dir,
        subset_available=args.subset_available,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    main()
