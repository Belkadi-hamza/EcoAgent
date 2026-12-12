"""Prepare data, train EfficientNet-B0, and evaluate only the selected test split."""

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
from zipfile import BadZipFile

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
import requests

from backend.agents.classification.manifest_schemas import CropManifest
from backend.agents.classification.model import CLASS_NAMES, MODEL_VERSION
from backend.agents.classification.training import (
    DEFAULT_CROP_ROOT,
    DEFAULT_NUM_WORKERS,
    _make_dataset,
    _set_seed,
    _validate_class_coverage,
    evaluate,
    train_model,
)
from scripts.download_taco import DEFAULT_OUT_DIR
from scripts.prepare_taco import prepare_taco

DEFAULT_PROCESSED_DIR = ROOT / "data" / "processed"
DEFAULT_MODEL_DIR = ROOT / "models" / "classification"
ACTIVE_MODEL_PATH = DEFAULT_MODEL_DIR / "waste_efficientnet_b0_v2.pt"
TRASHNET_MODEL_VERSION = "waste_efficientnet_b0_trashnet_v1"

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)


def _read_manifest(path: Path) -> CropManifest:
    return CropManifest.model_validate_json(path.read_text(encoding="utf-8"))


def _class_counts(manifest: CropManifest) -> dict[str, int]:
    return dict(Counter(entry.waste_category for entry in manifest.entries))


def _train_trashnet_fallback(
    *,
    epochs: int,
    batch_size: int,
    lr: float,
    num_workers: int,
    seed: int,
    device: str,
    model_dir: Path,
    processed_dir: Path,
    taco_report: dict[str, Any] | None,
    reason: str,
) -> dict[str, Any]:
    """Train and evaluate the six-class TrashNet fallback on source-level splits."""
    from backend.agents.classification.model import WasteClassifier, save_model
    from scripts.download_trashnet import (
        DEFAULT_OUT_DIR as TRASHNET_DATA_DIR,
        TRASHNET_CLASSES,
        download_trashnet,
    )

    download_trashnet(
        TRASHNET_DATA_DIR,
        processed_dir=processed_dir,
        seed=seed,
    )
    manifests = {
        split_name: _read_manifest(processed_dir / f"trashnet_split_{split_name}.json")
        for split_name in ("train", "val", "test")
    }
    for split_name in ("train", "test"):
        dataset = _make_dataset(
            manifests[split_name],
            crop_root=TRASHNET_DATA_DIR,
            train=False,
            classes=TRASHNET_CLASSES,
        )
        _validate_class_coverage(
            dataset,
            split_name=split_name,
            minimum_per_class=10,
        )

    torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
    _set_seed(seed)
    classifier, history = train_model(
        manifests["train"],
        manifests["val"],
        epochs=epochs,
        batch_size=batch_size,
        lr=lr,
        device=device,
        seed=seed,
        crop_root=TRASHNET_DATA_DIR,
        model=WasteClassifier(
            n_classes=len(TRASHNET_CLASSES),
            classes=TRASHNET_CLASSES,
        ),
        num_workers=num_workers,
    )
    classifier.model_version = TRASHNET_MODEL_VERSION
    validation_result = evaluate(
        classifier,
        manifests["val"],
        device=device,
        crop_root=TRASHNET_DATA_DIR,
        output_dir=model_dir,
        split_name="trashnet_validation",
        num_workers=num_workers,
    )
    test_result = evaluate(
        classifier,
        manifests["test"],
        device=device,
        crop_root=TRASHNET_DATA_DIR,
        output_dir=model_dir,
        split_name="trashnet_test",
        num_workers=num_workers,
    )
    trained_at = datetime.now(timezone.utc).isoformat()
    metadata: dict[str, Any] = {
        "model_version": TRASHNET_MODEL_VERSION,
        "trained_at": trained_at,
        "architecture": "EfficientNet-B0",
        "pretrained_weights": "EfficientNet_B0_Weights.IMAGENET1K_V1",
        "backbone_frozen": True,
        "trainable_parameters": "final classifier layer only",
        "classes": list(TRASHNET_CLASSES),
        "missing_classes": ["organic", "unknown"],
        "dataset_provenance": "trashnet_v1",
        "dataset_license_note": (
            "Image-level license not specified by upstream; local evaluation only."
        ),
        "is_synthetic": False,
        "seed": seed,
        "epochs_requested": epochs,
        "epochs_completed": len(history),
        "batch_size": batch_size,
        "learning_rate": lr,
        "optimizer": "AdamW",
        "scheduler": "OneCycleLR",
        "augmentation": "RandAugment(num_ops=2,magnitude=9)+MixUp(alpha=0.2)",
        "train_accuracy_metric": "expected top-1 over MixUp label mixture",
        "num_workers": num_workers,
        "device": device,
        "n_train": len(manifests["train"].entries),
        "n_val": validation_result.n_samples,
        "n_test": test_result.n_samples,
        "train_counts": _class_counts(manifests["train"]),
        "val_counts": _class_counts(manifests["val"]),
        "test_counts": _class_counts(manifests["test"]),
        "training_history": history,
        "val_accuracy": validation_result.accuracy_top1,
        "test_accuracy": test_result.accuracy_top1,
        "test_accuracy_top3": test_result.accuracy_top3,
        "test_evaluation_timestamp": test_result.timestamp.isoformat(),
    }
    model_dir.mkdir(parents=True, exist_ok=True)
    save_model(
        classifier,
        ACTIVE_MODEL_PATH if model_dir == DEFAULT_MODEL_DIR else model_dir / ACTIVE_MODEL_PATH.name,
        {
            **metadata,
            "val_accuracy": validation_result.accuracy_top1,
            "test_accuracy": test_result.accuracy_top1,
        },
    )
    report: dict[str, Any] = {
        "model": metadata,
        "validation": validation_result.model_dump(mode="json"),
        "test": test_result.model_dump(mode="json"),
        "fallback_reason": reason,
        "taco_baseline": taco_report,
        "test_set_independent": True,
        "test_set_used_for_checkpoint_selection": False,
        "test_set_used_to_trigger_fallback": False,
    }
    (model_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    (model_dir / "evaluation_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    verdict = (
        "Honest accuracy: "
        f"top1={test_result.accuracy_top1:.2%} "
        f"top3={test_result.accuracy_top3:.2%} on independent TrashNet test set"
    )
    logger.info(
        json.dumps(
            {
                "event": "trashnet_fallback_completed",
                "fallback_reason": reason,
                "model_path": str(ACTIVE_MODEL_PATH),
                "evaluation_report": str(model_dir / "evaluation_report.json"),
                "n_train": metadata["n_train"],
                "n_val": metadata["n_val"],
                "n_test": metadata["n_test"],
                "verdict": verdict,
            }
        )
    )
    print(verdict)
    return report


def train_classifier(
    *,
    epochs: int = 15,
    batch_size: int = 32,
    lr: float = 1e-3,
    num_workers: int = DEFAULT_NUM_WORKERS,
    seed: int = 42,
    min_area_px: int = 1024,
    device: str = "cpu",
    crop_root: Path = DEFAULT_CROP_ROOT,
    processed_dir: Path = DEFAULT_PROCESSED_DIR,
    model_dir: Path = DEFAULT_MODEL_DIR,
    force_trashnet: bool = False,
) -> dict[str, Any]:
    """Run dataset preparation if needed, train on train/val only, and evaluate test."""
    if device != "cpu":
        raise ValueError("This Phase 4ter training pipeline is CPU-only.")
    if force_trashnet:
        taco_report_path = model_dir / "taco_evaluation_report.json"
        taco_report = (
            json.loads(taco_report_path.read_text(encoding="utf-8"))
            if taco_report_path.is_file()
            else None
        )
        return _train_trashnet_fallback(
            epochs=epochs,
            batch_size=batch_size,
            lr=lr,
            num_workers=num_workers,
            seed=seed,
            device=device,
            model_dir=model_dir,
            processed_dir=processed_dir,
            taco_report=taco_report,
            reason="TrashNet fallback explicitly requested by the operator.",
        )
    manifest_paths = {
        split_name: processed_dir / f"taco_split_{split_name}.json"
        for split_name in ("train", "val", "test")
    }
    download_manifest_path = DEFAULT_OUT_DIR / "download_manifest.json"
    prepared_source_count_path = processed_dir / "taco_prepared_source_image_count.txt"
    downloaded_source_count: int | None = None
    dataset_is_subset = True
    if download_manifest_path.is_file():
        download_manifest = json.loads(
            download_manifest_path.read_text(encoding="utf-8")
        )
        downloaded_source_count = len(download_manifest.get("images", []))
        dataset_is_subset = bool(download_manifest.get("is_subset", False))
    prepared_source_count = (
        int(prepared_source_count_path.read_text(encoding="utf-8").strip())
        if prepared_source_count_path.is_file()
        else None
    )
    if (
        not all(path.exists() for path in manifest_paths.values())
        or downloaded_source_count is None
        or prepared_source_count != downloaded_source_count
    ):
        try:
            prepare_taco(
                min_area_px=min_area_px,
                seed=seed,
                out_dir=crop_root,
                dataset_dir=DEFAULT_OUT_DIR,
                subset_available=dataset_is_subset,
            )
        except (
            requests.RequestException,
            OSError,
            TimeoutError,
            ValueError,
            BadZipFile,
        ) as exc:
            reason = f"TACO data preparation failed: {exc}"
            logger.warning(
                json.dumps(
                    {
                        "event": "automatic_trashnet_fallback",
                        "reason": reason,
                    }
                )
            )
            return _train_trashnet_fallback(
                epochs=epochs,
                batch_size=batch_size,
                lr=lr,
                num_workers=num_workers,
                seed=seed,
                device=device,
                model_dir=model_dir,
                processed_dir=processed_dir,
                taco_report=None,
                reason=reason,
            )

    manifests = {
        split_name: _read_manifest(path)
        for split_name, path in manifest_paths.items()
    }
    try:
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
    except (OSError, ValueError) as exc:
        reason = f"TACO split lacks required per-class coverage: {exc}"
        logger.warning(
            json.dumps(
                {
                    "event": "automatic_trashnet_fallback",
                    "reason": reason,
                }
            )
        )
        return _train_trashnet_fallback(
            epochs=epochs,
            batch_size=batch_size,
            lr=lr,
            num_workers=num_workers,
            seed=seed,
            device=device,
            model_dir=model_dir,
            processed_dir=processed_dir,
            taco_report=None,
            reason=reason,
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
        num_workers=num_workers,
    )
    validation_result = evaluate(
        classifier,
        manifests["val"],
        device=device,
        crop_root=crop_root,
        output_dir=model_dir,
        split_name="efficientnet_taco_validation",
        num_workers=num_workers,
    )
    if validation_result.accuracy_top1 < 0.30:
        reason = (
            "EfficientNet-B0 on TACO did not meet the validation-only "
            f"minimum of 30%: validation top-1={validation_result.accuracy_top1:.2%}."
        )
        logger.warning(
            json.dumps(
                {
                    "event": "automatic_trashnet_fallback",
                    "reason": reason,
                }
            )
        )
        return _train_trashnet_fallback(
            epochs=epochs,
            batch_size=batch_size,
            lr=lr,
            num_workers=num_workers,
            seed=seed,
            device=device,
            model_dir=model_dir,
            processed_dir=processed_dir,
            taco_report={
                "validation": validation_result.model_dump(mode="json"),
                "test": None,
                "test_set_used_for_checkpoint_selection": False,
            },
            reason=reason,
        )

    # Test data is first accessed only after the validation-based model choice.
    test_result = evaluate(
        classifier,
        manifests["test"],
        device=device,
        crop_root=crop_root,
        output_dir=model_dir,
        split_name="efficientnet_taco_test",
        num_workers=num_workers,
    )
    trained_at = datetime.now(timezone.utc).isoformat()
    model_metadata: dict[str, Any] = {
        "model_version": MODEL_VERSION,
        "trained_at": trained_at,
        "architecture": "EfficientNet-B0",
        "pretrained_weights": "EfficientNet_B0_Weights.IMAGENET1K_V1",
        "backbone_frozen": True,
        "trainable_parameters": "final classifier layer only",
        "classes": list(CLASS_NAMES),
        "excluded_class": {
            "category": "organic",
            "reason": "TACO contains only 8 Food waste annotations; insufficient for the minimum independent split sizes.",
        },
        "dataset_provenance": "taco_v1",
        "dataset_source_images": downloaded_source_count,
        "is_synthetic": False,
        "seed": seed,
        "epochs_requested": epochs,
        "epochs_completed": len(history),
        "batch_size": batch_size,
        "learning_rate": lr,
        "optimizer": "AdamW",
        "scheduler": "OneCycleLR",
        "augmentation": "RandAugment(num_ops=2,magnitude=9)+MixUp(alpha=0.2)",
        "train_accuracy_metric": "expected top-1 over MixUp label mixture",
        "num_workers": num_workers,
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
    model_path = (
        ACTIVE_MODEL_PATH
        if model_dir == DEFAULT_MODEL_DIR
        else model_dir / ACTIVE_MODEL_PATH.name
    )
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
        "test_set_used_for_checkpoint_selection": False,
        "test_set_used_to_trigger_fallback": False,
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
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--num-workers", type=int, default=DEFAULT_NUM_WORKERS)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min-area-px", type=int, default=1024)
    parser.add_argument("--device", choices=("cpu",), default="cpu")
    parser.add_argument(
        "--force-trashnet",
        action="store_true",
        help="Skip TACO and run the local TrashNet fallback.",
    )
    args = parser.parse_args()
    train_classifier(
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        num_workers=args.num_workers,
        seed=args.seed,
        min_area_px=args.min_area_px,
        device=args.device,
        force_trashnet=args.force_trashnet,
    )


if __name__ == "__main__":
    main()
