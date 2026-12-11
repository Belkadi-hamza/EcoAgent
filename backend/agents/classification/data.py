"""TACO COCO annotation loading and explicit category mapping."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from backend.agents.classification.schemas import WasteCategory

logger = logging.getLogger(__name__)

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
