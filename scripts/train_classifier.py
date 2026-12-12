"""Prepare TACO, train frozen-backbone ResNet18, and report a held-out test once."""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch

from backend.agents.classification.manifest_schemas import CropManifest
from backend.agents.classification.model import CLASS_NAMES, MODEL_VERSION
from backend.agents.classification.training import (
    DEFAULT_CROP_ROOT,
    _make_dataset,
    _validate_class_coverage,
    evaluate,
    train_model,
)
from scripts.download_taco import DEFAULT_OUT_DIR
from scripts.prepare_taco import prepare_taco

DEFAULT_PROCESSED_DIR = ROOT / "data" / "processed"
DEFAULT_MODEL_DIR = ROOT / "models" / "classification"

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)


def _read_manifest(path: Path) -> CropManifest:
    return CropManifest.model_validate_json(path.read_text(encoding="utf-8"))


def _class_counts(manifest: CropManifest) -> dict[str, int]:
    return dict(Counter(entry.waste_category for entry in manifest.entries))


def train_classifier(
    *,
    epochs: int = 10,
    batch_size: int = 32,
    lr: float = 1e-3,
    seed: int = 42,
    min_area_px: int = 1024,
    device: str = "cpu",
    crop_root: Path = DEFAULT_CROP_ROOT,
    processed_dir: Path = DEFAULT_PROCESSED_DIR,
    model_dir: Path = DEFAULT_MODEL_DIR,
) -> dict[str, Any]:
    """Run dataset preparation if needed, train on train/val only, and evaluate test."""
    if device != "cpu":
        raise ValueError("This Phase 4ter training pipeline is CPU-only.")
    manifest_paths = {
        split_name: processed_dir / f"taco_split_{split_name}.json"
        for split_name in ("train", "val", "test")
    }
    if not all(path.exists() for path in manifest_paths.values()):
        prepare_taco(
            min_area_px=min_area_px,
            seed=seed,
            out_dir=crop_root,
            dataset_dir=DEFAULT_OUT_DIR,
        )

    manifests = {
        split_name: _read_manifest(path)
        for split_name, path in manifest_paths.items()
    }
    for split_name in ("train", "test"):
        dataset = _make_dataset(
            manifests[split_name],
            crop_root=crop_root,
            train=False,
            classes=CLASS_NAMES,
        )
        _validate_class_coverage(
            dataset,
            split_name=split_name,
            minimum_per_class=10,
        )

    torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
    classifier, history = train_model(
        manifests["train"],
        manifests["val"],
        epochs=epochs,
        batch_size=batch_size,
        lr=lr,
        device=device,
        seed=seed,
        crop_root=crop_root,
    )
    validation_result = evaluate(
        classifier,
        manifests["val"],
        device=device,
        crop_root=crop_root,
        output_dir=model_dir,
        split_name="validation",
    )
    # Test data is first accessed here, after the final model was selected by val accuracy.
    test_result = evaluate(
        classifier,
        manifests["test"],
        device=device,
        crop_root=crop_root,
        output_dir=model_dir,
        split_name="test",
    )
    trained_at = datetime.now(timezone.utc).isoformat()
    model_metadata: dict[str, Any] = {
        "model_version": MODEL_VERSION,
        "trained_at": trained_at,
        "architecture": "ResNet18",
        "pretrained_weights": "ResNet18_Weights.IMAGENET1K_V1",
        "backbone_frozen": True,
        "trainable_parameters": "final fully-connected layer only",
        "classes": list(CLASS_NAMES),
        "excluded_class": {
            "category": "organic",
            "reason": "TACO contains only 8 Food waste annotations; insufficient for the minimum independent split sizes.",
        },
        "dataset_provenance": "taco_v1",
        "is_synthetic": False,
        "seed": seed,
        "epochs_requested": epochs,
        "epochs_completed": len(history),
        "batch_size": batch_size,
        "learning_rate": lr,
        "device": device,
        "min_area_px": min_area_px,
        "n_train": sum(
            count
            for name, count in _class_counts(manifests["train"]).items()
            if name in CLASS_NAMES
        ),
        "n_val": validation_result.n_samples,
        "n_test": test_result.n_samples,
        "train_counts": {
            name: count
            for name, count in _class_counts(manifests["train"]).items()
            if name in CLASS_NAMES
        },
        "val_counts": {
            name: count
            for name, count in _class_counts(manifests["val"]).items()
            if name in CLASS_NAMES
        },
        "test_counts": {
            name: count
            for name, count in _class_counts(manifests["test"]).items()
            if name in CLASS_NAMES
        },
        "training_history": history,
        "val_accuracy": validation_result.accuracy_top1,
        "test_accuracy": test_result.accuracy_top1,
        "test_accuracy_top3": test_result.accuracy_top3,
        "test_evaluation_timestamp": test_result.timestamp.isoformat(),
    }
    model_path = model_dir / "waste_resnet18_v1.pt"
    from backend.agents.classification.model import save_model

    save_model(
        classifier,
        model_path,
        {
            **model_metadata,
            "val_accuracy": validation_result.accuracy_top1,
            "test_accuracy": test_result.accuracy_top1,
        },
    )

    report = {
        "model": model_metadata,
        "validation": validation_result.model_dump(mode="json"),
        "test": test_result.model_dump(mode="json"),
        "test_set_independent": True,
        "test_set_used_for_training_or_selection": False,
    }
    (model_dir / "metadata.json").write_text(
        json.dumps(model_metadata, indent=2), encoding="utf-8"
    )
    (model_dir / "evaluation_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    verdict = (
        "Honest accuracy: "
        f"top1={test_result.accuracy_top1:.2%} "
        f"top3={test_result.accuracy_top3:.2%} on independent test set"
    )
    logger.info(
        json.dumps(
            {
                "event": "classification_training_completed",
                "model_path": str(model_path),
                "evaluation_report": str(model_dir / "evaluation_report.json"),
                "n_train": model_metadata["n_train"],
                "n_val": validation_result.n_samples,
                "n_test": test_result.n_samples,
                "verdict": verdict,
            }
        )
    )
    print(verdict)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min-area-px", type=int, default=1024)
    parser.add_argument("--device", choices=("cpu",), default="cpu")
    args = parser.parse_args()
    train_classifier(
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        seed=args.seed,
        min_area_px=args.min_area_px,
        device=args.device,
    )


if __name__ == "__main__":
    main()
