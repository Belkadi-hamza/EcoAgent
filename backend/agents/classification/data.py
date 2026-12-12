"""TACO COCO annotation loading and explicit category mapping."""

from __future__ import annotations

import json
import logging
import math
import random
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from pathlib import PurePosixPath
from typing import Any, Literal

from backend.agents.classification.manifest_schemas import (
    CropEntry,
    CropManifest,
    SplitManifest,
)
from backend.agents.classification.schemas import WasteCategory

logger = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parents[3]

# Every category in the pinned 60-category TACO v1 annotation file has an explicit mapping.
TACO_TO_WASTE_MAP: dict[str, WasteCategory] = {
    "Aluminium foil": "metal",
    "Battery": "metal",
    "Aluminium blister pack": "metal",
    "Carded blister pack": "plastic",
    "Other plastic bottle": "plastic",
    "Clear plastic bottle": "plastic",
    "Plastic bottle": "plastic",
    "Glass bottle": "glass",
    "Plastic bottle cap": "plastic",
    "Metal bottle cap": "metal",
    "Broken glass": "glass",
    "Food Can": "metal",
    "Aerosol": "metal",
    "Drink can": "metal",
    "Toilet tube": "cardboard",
    "Other carton": "cardboard",
    "Egg carton": "cardboard",
    "Drink carton": "cardboard",
    "Corrugated carton": "cardboard",
    "Meal carton": "cardboard",
    "Pizza box": "cardboard",
    "Paper cup": "paper",
    "Disposable plastic cup": "plastic",
    "Foam cup": "plastic",
    "Glass cup": "glass",
    "Other plastic cup": "plastic",
    "Food waste": "organic",
    "Glass jar": "glass",
    "Plastic lid": "plastic",
    "Metal lid": "metal",
    "Other plastic": "plastic",
    "Magazine paper": "paper",
    "Tissues": "paper",
    "Wrapping paper": "paper",
    "Normal paper": "paper",
    "Paper bag": "paper",
    "Plastified paper bag": "plastic",
    "Plastic film": "plastic",
    "Six pack rings": "plastic",
    "Garbage bag": "plastic",
    "Other plastic wrapper": "plastic",
    "Single-use carrier bag": "plastic",
    "Polypropylene bag": "plastic",
    "Crisp packet": "plastic",
    "Spread tub": "plastic",
    "Tupperware": "plastic",
    "Disposable food container": "plastic",
    "Foam food container": "plastic",
    "Other plastic container": "plastic",
    "Plastic glooves": "plastic",
    "Plastic utensils": "plastic",
    "Pop tab": "metal",
    "Rope & strings": "trash",
    "Scrap metal": "metal",
    "Shoe": "trash",
    "Squeezable tube": "plastic",
    "Plastic straw": "plastic",
    "Paper straw": "paper",
    "Styrofoam piece": "plastic",
    "Unlabeled litter": "unknown",
    "Cigarette": "trash",
}
_NORMALIZED_CATEGORY_MAP = {
    category.casefold(): waste_category
    for category, waste_category in TACO_TO_WASTE_MAP.items()
}


def load_taco_annotations(path: Path) -> dict[str, Any]:
    """Load a COCO-format TACO annotation file and return its raw dataset dictionary.

    pycocotools is imported lazily so schema-only and non-dataset code paths do not
    require its native extension at import time.
    """
    from pycocotools.coco import COCO

    coco = COCO(str(path))
    return coco.dataset


def map_taco_to_waste_category(taco_category: str) -> WasteCategory:
    """Map a TACO category name to an EcoAgent category; unknown labels are logged."""
    category = _NORMALIZED_CATEGORY_MAP.get(taco_category.strip().casefold())
    if category is None:
        logger.warning(
            json.dumps(
                {
                    "event": "unmapped_taco_category",
                    "taco_category": taco_category,
                    "mapped_category": "unknown",
                }
            )
        )
        return "unknown"
    return category


def _license_for_image(
    image: dict[str, Any], licenses: list[dict[str, Any]]
) -> str:
    """Preserve the image-level license verbatim, resolving numeric COCO license IDs."""
    value = image.get("license")
    if value is None or value == "":
        return "unspecified by TACO annotations"
    if isinstance(value, int):
        license_record = next(
            (record for record in licenses if record.get("id") == value), None
        )
        if license_record is None:
            return f"unresolved TACO license id: {value}"
        name = str(license_record.get("name", f"TACO license id {value}"))
        url = license_record.get("url")
        return f"{name} ({url})" if url else name
    return f"{value} (as reported by TACO annotations)"


def _safe_relative_path(file_name: str) -> Path:
    """Reject absolute and parent-traversing paths from annotation metadata."""
    if "\\" in file_name:
        raise ValueError(f"Unsafe TACO file_name path: {file_name!r}")
    relative = PurePosixPath(file_name)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError(f"Unsafe TACO file_name path: {file_name!r}")
    return Path(*relative.parts)


def _build_manifest(
    entries: list[CropEntry],
    *,
    seed: int,
    dataset_provenance: Literal["taco_v1", "trashnet_v1"] = "taco_v1",
    n_skipped_small: int = 0,
) -> CropManifest:
    counts = dict(sorted(Counter(entry.waste_category for entry in entries).items()))
    return CropManifest(
        entries=entries,
        n_total=len(entries),
        n_per_category=counts,
        dataset_provenance=dataset_provenance,
        generated_at=datetime.now(timezone.utc),
        seed=seed,
        n_skipped_small=n_skipped_small,
    )


def extract_crops(
    annotations: dict[str, Any],
    images_dir: Path,
    output_dir: Path,
    min_area_px: int = 1024,
    *,
    seed: int = 42,
    manifest_path: Path | None = None,
) -> CropManifest:
    """Crop valid TACO bounding boxes, retain per-image license provenance, and write a manifest.

    Crops smaller than ``min_area_px`` after clipping to image bounds are skipped.
    ``crop_path`` entries are relative to ``output_dir``. The default manifest path
    is ``data/processed/taco_crops_manifest.json``.
    """
    if min_area_px <= 0:
        raise ValueError("min_area_px must be positive.")

    images_by_id = {image["id"]: image for image in annotations.get("images", [])}
    categories_by_id = {
        category["id"]: category["name"]
        for category in annotations.get("categories", [])
    }
    licenses = annotations.get("licenses", [])
    crop_entries: list[CropEntry] = []
    skipped_small = 0

    from PIL import Image

    for annotation in annotations.get("annotations", []):
        image = images_by_id.get(annotation.get("image_id"))
        if image is None:
            logger.warning(
                json.dumps(
                    {
                        "event": "crop_skipped_missing_source",
                        "annotation_id": annotation.get("id"),
                        "image_id": annotation.get("image_id"),
                    }
                )
            )
            continue
        bbox = annotation.get("bbox")
        if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
            logger.warning(
                json.dumps(
                    {
                        "event": "crop_skipped_invalid_bbox",
                        "annotation_id": annotation.get("id"),
                    }
                )
            )
            continue
        x, y, width, height = (float(value) for value in bbox)
        if width <= 0 or height <= 0:
            continue

        source_path = images_dir / _safe_relative_path(str(image["file_name"]))
        with Image.open(source_path) as source_image:
            left = max(0, math.floor(x))
            top = max(0, math.floor(y))
            right = min(source_image.width, math.ceil(x + width))
            bottom = min(source_image.height, math.ceil(y + height))
            area_px = max(0, right - left) * max(0, bottom - top)
            if area_px == 0 or area_px < min_area_px:
                skipped_small += 1
                continue
            crop = source_image.crop((left, top, right, bottom)).convert("RGB")

        taco_category = categories_by_id.get(
            annotation.get("category_id"), "Unmapped category"
        )
        waste_category = map_taco_to_waste_category(taco_category)
        annotation_id = annotation.get("id", len(crop_entries))
        relative_crop_path = (
            Path(waste_category)
            / f"image_{image['id']}_annotation_{annotation_id}.jpg"
        )
        destination = output_dir / relative_crop_path
        destination.parent.mkdir(parents=True, exist_ok=True)
        crop.save(destination, format="JPEG", quality=95)
        crop_entries.append(
            CropEntry(
                crop_path=relative_crop_path.as_posix(),
                source_image_id=int(image["id"]),
                taco_category=taco_category,
                waste_category=waste_category,
                license=_license_for_image(image, licenses),
                area_px=area_px,
                bbox=tuple(float(value) for value in bbox),
            )
        )

    manifest = _build_manifest(
        crop_entries, seed=seed, n_skipped_small=skipped_small
    )
    target_manifest = manifest_path or (
        PROJECT_ROOT / "data" / "processed" / "taco_crops_manifest.json"
    )
    target_manifest.parent.mkdir(parents=True, exist_ok=True)
    target_manifest.write_text(
        manifest.model_dump_json(indent=2), encoding="utf-8"
    )
    logger.info(
        json.dumps(
            {
                "event": "taco_crops_extracted",
                "n_crops_extracted": manifest.n_total,
                "n_crops_skipped_small": manifest.n_skipped_small,
                "n_per_category": manifest.n_per_category,
                "manifest_path": str(target_manifest),
            }
        )
    )
    return manifest


def split_train_val_test(
    manifest: CropManifest,
    ratios: tuple[float, float, float] = (0.7, 0.15, 0.15),
    seed: int = 42,
    stratify_by: str = "waste_category",
    *,
    output_dir: Path | None = None,
    output_prefix: str = "taco",
) -> SplitManifest:
    """Create deterministic category-aware splits grouped by source image.

    All crops from a source image are assigned to exactly one split. Category
    crop counts are balanced greedily against the requested ratios; group-level
    constraints can make exact ratios impossible for small datasets.
    """
    if stratify_by != "waste_category":
        raise ValueError("stratify_by currently supports only 'waste_category'.")
    if not output_prefix.isidentifier():
        raise ValueError("output_prefix must be a simple identifier.")
    if len(ratios) != 3 or any(ratio <= 0 for ratio in ratios):
        raise ValueError("ratios must contain three positive values.")
    if not math.isclose(sum(ratios), 1.0, abs_tol=1e-8):
        raise ValueError("ratios must sum to 1.")

    grouped_entries: dict[int, list[CropEntry]] = defaultdict(list)
    for entry in manifest.entries:
        grouped_entries[entry.source_image_id].append(entry)
    if len(grouped_entries) < 3:
        raise ValueError("At least three source images are required for three splits.")

    category_totals = Counter(entry.waste_category for entry in manifest.entries)
    group_counts = {
        image_id: Counter(entry.waste_category for entry in entries)
        for image_id, entries in grouped_entries.items()
    }
    category_source_counts = Counter(
        category for counts in group_counts.values() for category in counts
    )
    rng = random.Random(seed)
    randomized_ids = list(grouped_entries)
    rng.shuffle(randomized_ids)
    tie_order = {image_id: position for position, image_id in enumerate(randomized_ids)}
    ordered_ids = sorted(
        grouped_entries,
        key=lambda image_id: (
            -sum(
                1 / category_source_counts[category]
                for category in group_counts[image_id]
            ),
            -len(grouped_entries[image_id]),
            tie_order[image_id],
        ),
    )

    assigned: list[list[int]] = [[], [], []]
    split_category_counts: list[Counter[str]] = [Counter(), Counter(), Counter()]
    split_crop_counts = [0, 0, 0]
    for image_id in ordered_ids:
        image_categories = group_counts[image_id]
        image_crop_count = len(grouped_entries[image_id])
        candidate_scores: list[tuple[float, int]] = []
        candidate_order = list(range(3))
        rng.shuffle(candidate_order)
        for split_index in candidate_order:
            ratio = ratios[split_index]
            delta = 0.0
            for category, total in category_totals.items():
                target = max(total * ratio, 1.0)
                current = split_category_counts[split_index][category]
                added = image_categories[category]
                delta += (
                    ((current + added - target) / target) ** 2
                    - ((current - target) / target) ** 2
                )
            target_images = max(len(grouped_entries) * ratio, 1.0)
            current_images = len(assigned[split_index])
            delta += (
                ((current_images + 1 - target_images) / target_images) ** 2
                - ((current_images - target_images) / target_images) ** 2
            )
            target_crops = max(manifest.n_total * ratio, 1.0)
            current_crops = split_crop_counts[split_index]
            delta += 0.25 * (
                ((current_crops + image_crop_count - target_crops) / target_crops)
                ** 2
                - ((current_crops - target_crops) / target_crops) ** 2
            )
            candidate_scores.append((delta, split_index))

        _, selected_split = min(candidate_scores)
        assigned[selected_split].append(image_id)
        split_category_counts[selected_split].update(image_categories)
        split_crop_counts[selected_split] += image_crop_count

    split_manifests = [
        _build_manifest(
            [
                entry
                for image_id in image_ids
                for entry in grouped_entries[image_id]
            ],
            seed=seed,
            dataset_provenance=manifest.dataset_provenance,
        )
        for image_ids in assigned
    ]
    result = SplitManifest(
        train=split_manifests[0],
        val=split_manifests[1],
        test=split_manifests[2],
    )

    destination_dir = output_dir or (PROJECT_ROOT / "data" / "processed")
    destination_dir.mkdir(parents=True, exist_ok=True)
    for split_name in ("train", "val", "test"):
        (destination_dir / f"{output_prefix}_split_{split_name}.json").write_text(
            getattr(result, split_name).model_dump_json(indent=2),
            encoding="utf-8",
        )
    logger.info(
        json.dumps(
            {
                "event": "taco_splits_created",
                "seed": seed,
                "ratios": ratios,
                "split_sizes": {
                    name: getattr(result, name).n_total
                    for name in ("train", "val", "test")
                },
                "split_category_counts": {
                    name: getattr(result, name).n_per_category
                    for name in ("train", "val", "test")
                },
            }
        )
    )
    return result
