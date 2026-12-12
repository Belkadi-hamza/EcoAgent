from __future__ import annotations

import random
from datetime import datetime, timezone
from pathlib import Path

import pytest
import torch
from PIL import Image

pytest.importorskip("torch")
pytest.importorskip("torchvision")

from backend.agents.classification.manifest_schemas import CropEntry, CropManifest
from backend.agents.classification.model import CLASS_NAMES, WasteClassifier
from backend.agents.classification.model import load_model, save_model
from backend.agents.classification.training import evaluate, train_model


@pytest.fixture
def synthetic_splits(tmp_path: Path):
    random.seed(42)
    colors = [
        (240, 20, 20),
        (20, 240, 20),
        (20, 20, 240),
        (240, 240, 20),
        (240, 20, 240),
        (20, 240, 240),
        (128, 128, 128),
    ]

    def make_manifest(
        split_name: str,
        samples_per_class: int,
        *,
        extra_first: bool = False,
    ) -> CropManifest:
        entries = []
        for class_index, category in enumerate(CLASS_NAMES):
            class_sample_count = samples_per_class + int(extra_first and class_index == 0)
            for sample_index in range(class_sample_count):
                relative_path = Path(category) / f"{split_name}_{sample_index}.png"
                output_path = tmp_path / relative_path
                output_path.parent.mkdir(parents=True, exist_ok=True)
                color = colors[class_index]
                Image.new("RGB", (48, 48), color).save(output_path)
                entries.append(
                    CropEntry(
                        crop_path=relative_path.as_posix(),
                        source_image_id=(
                            {"train": 10_000, "val": 20_000, "test": 30_000}[split_name]
                            + class_index * samples_per_class
                            + sample_index
                        ),
                        taco_category=f"Synthetic {category}",
                        waste_category=category,
                        license="synthetic test fixture",
                        area_px=48 * 48,
                        bbox=(0, 0, 48, 48),
                    )
                )
        counts = {
            category: sum(entry.waste_category == category for entry in entries)
            for category in CLASS_NAMES
        }
        return CropManifest(
            entries=entries,
            n_total=len(entries),
            n_per_category=counts,
            generated_at=datetime.now(timezone.utc),
            seed=42,
        )

    return {
        "root": tmp_path,
        "train": make_manifest("train", 7, extra_first=True),
        "val": make_manifest("val", 2),
        "test": make_manifest("test", 2),
    }


def test_train_small_subset_beats_random_baseline(synthetic_splits):
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        torch.manual_seed(42)
        model, history = train_model(
            synthetic_splits["train"],
            synthetic_splits["val"],
            epochs=2,
            batch_size=28,
            lr=1e-3,
            seed=42,
            crop_root=synthetic_splits["root"],
            model=WasteClassifier(),
            num_workers=0,
        )
        result = evaluate(
            model,
            synthetic_splits["val"],
            crop_root=synthetic_splits["root"],
            num_workers=0,
        )
    finally:
        torch.set_num_threads(previous_threads)

    assert history
    assert result.n_samples == len(CLASS_NAMES) * 2
    assert result.accuracy_top1 > 1 / len(CLASS_NAMES)


def test_evaluate_returns_seven_by_seven_confusion_matrix(synthetic_splits):
    result = evaluate(
        WasteClassifier(weights=None),
        synthetic_splits["test"],
        crop_root=synthetic_splits["root"],
        num_workers=0,
    )

    assert len(result.confusion_matrix) == 7
    assert all(len(row) == 7 for row in result.confusion_matrix)


def test_save_load_roundtrip_preserves_predictions(tmp_path: Path):
    model = WasteClassifier(weights=None).eval()
    metadata = {
        "val_accuracy": 0.5,
        "test_accuracy": 0.4,
        "model_version": "test-version",
        "trained_at": "2025-01-01T00:00:00+00:00",
    }
    checkpoint_path = tmp_path / "model.pt"
    save_model(model, checkpoint_path, metadata)
    loaded, loaded_metadata = load_model(checkpoint_path)
    sample = torch.zeros((1, 3, 100, 100))

    with torch.inference_mode():
        original_predictions = model(sample)
        loaded_predictions = loaded(sample)

    assert torch.equal(original_predictions, loaded_predictions)
    assert loaded_metadata["model_version"] == "test-version"


def test_save_load_preserves_six_class_trashnet_contract(tmp_path: Path):
    trashnet_classes = ("glass", "paper", "cardboard", "plastic", "metal", "trash")
    model = WasteClassifier(
        n_classes=len(trashnet_classes),
        weights=None,
        classes=trashnet_classes,
    )
    metadata = {
        "val_accuracy": 0.6,
        "test_accuracy": 0.55,
        "model_version": "waste_efficientnet_b0_trashnet_v1",
        "trained_at": "2026-12-12T00:00:00+00:00",
    }

    checkpoint_path = tmp_path / "trashnet.pt"
    save_model(model, checkpoint_path, metadata)
    loaded, _ = load_model(checkpoint_path)

    assert loaded.classes == trashnet_classes
    assert loaded.model_version == metadata["model_version"]


def test_model_accepts_non_224_input_size():
    model = WasteClassifier(weights=None).eval()

    with torch.inference_mode():
        logits = model(torch.zeros((1, 3, 100, 100)))

    assert tuple(logits.shape) == (1, 7)


def test_only_final_classifier_head_is_trainable():
    model = WasteClassifier(weights=None)
    model.train()

    assert all(
        not parameter.requires_grad
        for name, parameter in model.named_parameters()
        if not name.startswith("backbone.classifier.1.")
    )
    assert all(
        parameter.requires_grad
        for parameter in model.backbone.classifier[1].parameters()
    )
    assert model.backbone.features.training is False
    assert model.backbone.classifier[0].training is True
    assert model.backbone.classifier[1].training is True


def test_evaluate_top3_accuracy_is_at_least_top1(synthetic_splits):
    result = evaluate(
        WasteClassifier(weights=None),
        synthetic_splits["test"],
        crop_root=synthetic_splits["root"],
        num_workers=0,
    )

    assert result.accuracy_top3 >= result.accuracy_top1
