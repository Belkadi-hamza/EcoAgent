from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from zipfile import ZipFile

from PIL import Image

from backend.agents.classification.manifest_schemas import CropManifest
from backend.agents.classification.training import EvaluationResult
from scripts import download_trashnet
from scripts import train_classifier


def test_trashnet_preparation_builds_six_class_source_splits(
    tmp_path: Path,
    monkeypatch,
):
    output_dir = tmp_path / "external"
    processed_dir = tmp_path / "processed"
    archive_path = output_dir / "dataset-resized.zip"
    archive_path.parent.mkdir(parents=True)
    with ZipFile(archive_path, "w") as archive:
        for category in download_trashnet.TRASHNET_CLASSES:
            for index in range(3):
                image_path = tmp_path / f"{category}-{index}.jpg"
                Image.new("RGB", (32, 32), (index * 30, 80, 120)).save(image_path)
                archive.write(
                    image_path,
                    f"dataset-resized/{category}/{category}-{index}.jpg",
                )
    monkeypatch.setattr(
        download_trashnet,
        "_download_archive",
        lambda _output_dir, _force: archive_path,
    )

    summary = download_trashnet.download_trashnet(
        output_dir,
        processed_dir=processed_dir,
    )

    manifest = CropManifest.model_validate_json(
        (processed_dir / "trashnet_manifest.json").read_text(encoding="utf-8")
    )
    train = CropManifest.model_validate_json(
        (processed_dir / "trashnet_split_train.json").read_text(encoding="utf-8")
    )
    val = CropManifest.model_validate_json(
        (processed_dir / "trashnet_split_val.json").read_text(encoding="utf-8")
    )
    test = CropManifest.model_validate_json(
        (processed_dir / "trashnet_split_test.json").read_text(encoding="utf-8")
    )
    assert summary["n_images"] == 18
    assert manifest.dataset_provenance == "trashnet_v1"
    assert train.dataset_provenance == "trashnet_v1"
    assert val.dataset_provenance == "trashnet_v1"
    assert test.dataset_provenance == "trashnet_v1"
    assert set(manifest.n_per_category) == set(download_trashnet.TRASHNET_CLASSES)
    split_sources = [
        {entry.source_image_id for entry in split.entries}
        for split in (train, val, test)
    ]
    assert not (split_sources[0] & split_sources[1])
    assert not (split_sources[0] & split_sources[2])
    assert not (split_sources[1] & split_sources[2])


def test_taco_validation_gate_falls_back_before_test_evaluation(
    tmp_path: Path,
    monkeypatch,
):
    processed_dir = tmp_path / "processed"
    processed_dir.mkdir()
    for split_name in ("train", "val", "test"):
        (processed_dir / f"taco_split_{split_name}.json").write_text("{}")
    (processed_dir / "taco_prepared_source_image_count.txt").write_text("1")

    taco_dir = tmp_path / "taco"
    taco_dir.mkdir()
    (taco_dir / "download_manifest.json").write_text(
        json.dumps({"images": [{}], "is_subset": False})
    )
    monkeypatch.setattr(train_classifier, "DEFAULT_OUT_DIR", taco_dir)
    monkeypatch.setattr(train_classifier, "_read_manifest", lambda _path: object())
    monkeypatch.setattr(
        train_classifier, "_make_dataset", lambda *_args, **_kwargs: object()
    )
    monkeypatch.setattr(
        train_classifier,
        "_validate_class_coverage",
        lambda *_args, **_kwargs: None,
    )
    monkeypatch.setattr(
        train_classifier,
        "train_model",
        lambda *_args, **_kwargs: (object(), []),
    )

    validation_result = EvaluationResult(
        accuracy_top1=0.19,
        accuracy_top3=0.4,
        confusion_matrix=[[1]],
        per_class_metrics={},
        n_samples=1,
        model_version="test-model",
        timestamp=datetime.now(timezone.utc),
        classes=["glass"],
    )
    evaluated_splits: list[str] = []

    def fake_evaluate(_model, _manifest, *, split_name: str, **_kwargs):
        evaluated_splits.append(split_name)
        return validation_result

    monkeypatch.setattr(train_classifier, "evaluate", fake_evaluate)
    fallback_args: dict = {}

    def fake_fallback(**kwargs):
        fallback_args.update(kwargs)
        return {"fallback": True}

    monkeypatch.setattr(train_classifier, "_train_trashnet_fallback", fake_fallback)

    result = train_classifier.train_classifier(
        epochs=1,
        batch_size=1,
        crop_root=tmp_path / "crops",
        processed_dir=processed_dir,
        model_dir=tmp_path / "models",
    )

    assert result == {"fallback": True}
    assert evaluated_splits == ["efficientnet_taco_validation"]
    assert fallback_args["taco_report"]["test"] is None
    assert "validation-only" in fallback_args["reason"]
