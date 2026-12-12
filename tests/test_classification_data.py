import json
from collections import Counter
from datetime import datetime, timezone

import pytest
from PIL import Image
from pydantic import ValidationError

from backend.agents.classification.data import (
    extract_crops,
    load_taco_annotations,
    map_taco_to_waste_category,
    split_train_val_test,
)
from backend.agents.classification.manifest_schemas import (
    CropEntry,
    CropManifest,
    SplitManifest,
)


def _entry(source_image_id: int, category: str = "plastic", index: int = 0) -> CropEntry:
    return CropEntry(
        crop_path=f"{category}/image_{source_image_id}_{index}.jpg",
        source_image_id=source_image_id,
        taco_category="Plastic bottle",
        waste_category=category,
        license="unspecified by TACO annotations",
        area_px=1600,
        bbox=(0, 0, 40, 40),
    )


def _manifest(entries: list[CropEntry], seed: int = 42) -> CropManifest:
    counts = dict(Counter(entry.waste_category for entry in entries))
    return CropManifest(
        entries=entries,
        n_total=len(entries),
        n_per_category=counts,
        generated_at=datetime.now(timezone.utc),
        seed=seed,
    )


def test_map_taco_category_known():
    assert map_taco_to_waste_category("Plastic bottle") == "plastic"


def test_map_taco_category_unknown(caplog):
    assert map_taco_to_waste_category("Random object") == "unknown"
    assert "unmapped_taco_category" in caplog.text


def test_load_taco_annotations_uses_coco_index(tmp_path):
    annotation_path = tmp_path / "annotations.json"
    annotation_path.write_text(
        json.dumps(
            {
                "images": [{"id": 1, "file_name": "image.jpg"}],
                "annotations": [
                    {
                        "id": 2,
                        "image_id": 1,
                        "category_id": 3,
                        "bbox": [0, 0, 20, 20],
                        "area": 400,
                        "iscrowd": 0,
                    }
                ],
                "categories": [{"id": 3, "name": "Plastic bottle"}],
                "licenses": [],
            }
        ),
        encoding="utf-8",
    )

    annotations = load_taco_annotations(annotation_path)

    assert annotations["images"][0]["id"] == 1
    assert annotations["annotations"][0]["category_id"] == 3


def test_extract_crops_skips_small_bbox(tmp_path):
    source_dir = tmp_path / "source"
    source_dir.mkdir()
    Image.new("RGB", (80, 80), color="white").save(source_dir / "image.jpg")
    annotations = {
        "images": [
            {"id": 12, "file_name": "image.jpg", "license": None},
        ],
        "categories": [{"id": 1, "name": "Plastic bottle"}],
        "annotations": [
            {"id": 1, "image_id": 12, "category_id": 1, "bbox": [2, 2, 10, 10]},
        ],
        "licenses": [],
    }

    manifest = extract_crops(
        annotations,
        source_dir,
        tmp_path / "crops",
        min_area_px=1024,
        manifest_path=tmp_path / "manifest.json",
    )

    assert manifest.n_total == 0
    assert manifest.n_skipped_small == 1
    assert (tmp_path / "manifest.json").exists()


def test_extract_crops_preserves_license_and_source_id(tmp_path):
    source_dir = tmp_path / "source"
    source_dir.mkdir()
    Image.new("RGB", (80, 80), color="white").save(source_dir / "image.jpg")
    annotations = {
        "images": [
            {"id": 12, "file_name": "image.jpg", "license": "CC"},
        ],
        "categories": [{"id": 1, "name": "Plastic bottle"}],
        "annotations": [
            {"id": 5, "image_id": 12, "category_id": 1, "bbox": [2, 2, 40, 40]},
        ],
        "licenses": [],
    }

    manifest = extract_crops(
        annotations,
        source_dir,
        tmp_path / "crops",
        min_area_px=1024,
        manifest_path=tmp_path / "manifest.json",
    )

    assert manifest.n_total == 1
    assert manifest.entries[0].source_image_id == 12
    assert manifest.entries[0].license == "CC (as reported by TACO annotations)"
    assert (tmp_path / "crops" / manifest.entries[0].crop_path).is_file()


def test_split_no_leakage(tmp_path):
    entries = [
        _entry(1, index=0),
        _entry(1, index=1),
        *[_entry(source_id) for source_id in range(2, 22)],
    ]

    split = split_train_val_test(
        _manifest(entries),
        seed=42,
        output_dir=tmp_path,
    )

    source_sets = [
        {entry.source_image_id for entry in part.entries}
        for part in (split.train, split.val, split.test)
    ]
    assert source_sets[0].isdisjoint(source_sets[1])
    assert source_sets[0].isdisjoint(source_sets[2])
    assert source_sets[1].isdisjoint(source_sets[2])
    assert len(source_sets[0] | source_sets[1] | source_sets[2]) == 21


def test_split_stratified(tmp_path):
    entries = [
        _entry(source_id, "plastic" if source_id % 2 == 0 else "paper")
        for source_id in range(100)
    ]

    split = split_train_val_test(
        _manifest(entries),
        ratios=(0.7, 0.15, 0.15),
        seed=42,
        output_dir=tmp_path,
    )

    for category in ("plastic", "paper"):
        total = sum(
            part.n_per_category.get(category, 0)
            for part in (split.train, split.val, split.test)
        )
        for part, expected_ratio in zip(
            (split.train, split.val, split.test), (0.7, 0.15, 0.15)
        ):
            actual_ratio = part.n_per_category.get(category, 0) / total
            assert abs(actual_ratio - expected_ratio) <= 0.05


def test_manifest_schema_valid():
    manifest = _manifest([_entry(1)])

    assert CropManifest.model_validate_json(manifest.model_dump_json()) == manifest


def test_split_deterministic_same_seed(tmp_path):
    manifest = _manifest(
        [
            _entry(source_id, "plastic" if source_id % 3 else "paper")
            for source_id in range(60)
        ]
    )

    first = split_train_val_test(manifest, seed=7, output_dir=tmp_path / "first")
    second = split_train_val_test(manifest, seed=7, output_dir=tmp_path / "second")

    for split_name in ("train", "val", "test"):
        first_ids = {
            entry.source_image_id for entry in getattr(first, split_name).entries
        }
        second_ids = {
            entry.source_image_id for entry in getattr(second, split_name).entries
        }
        assert first_ids == second_ids


def test_split_manifest_rejects_source_leakage():
    with pytest.raises(ValidationError, match="source image"):
        SplitManifest(
            train=_manifest([_entry(1)]),
            val=_manifest([_entry(1)]),
            test=_manifest([_entry(2)]),
        )


def test_split_requires_three_source_images():
    with pytest.raises(ValueError, match="At least three source images"):
        split_train_val_test(_manifest([_entry(1), _entry(2)]))
