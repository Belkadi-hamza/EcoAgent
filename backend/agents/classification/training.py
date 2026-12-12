"""Reproducible CPU-only EfficientNet training and held-out evaluation."""

from __future__ import annotations

import json
import logging
import random
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from pydantic import BaseModel, ConfigDict, Field
from sklearn.metrics import classification_report, confusion_matrix
from torch import Tensor, nn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from backend.agents.classification.manifest_schemas import CropManifest
from backend.agents.classification.schemas import ALL_WASTE_CATEGORIES
from backend.agents.classification.model import (
    CLASS_NAMES,
    MODEL_VERSION,
    WasteClassifier,
    get_transforms,
)

logger = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CROP_ROOT = PROJECT_ROOT / "data" / "processed" / "taco_crops"
DEFAULT_NUM_WORKERS = 4
MIXUP_ALPHA = 0.2


class EvaluationResult(BaseModel):
    """Measured classification metrics for one explicitly identified data split."""

    model_config = ConfigDict(extra="forbid")

    accuracy_top1: float = Field(ge=0, le=1)
    accuracy_top3: float = Field(ge=0, le=1)
    confusion_matrix: list[list[int]]
    per_class_metrics: dict[str, dict[str, float]]
    n_samples: int = Field(ge=1)
    model_version: str
    timestamp: datetime
    classes: list[str]


class _CropDataset(Dataset[tuple[Tensor, int]]):
    """Manifest-backed image dataset excluding explicitly unsupported labels."""

    def __init__(
        self,
        manifest: CropManifest,
        *,
        crop_root: Path,
        transform: Any,
        classes: tuple[str, ...],
    ) -> None:
        self.crop_root = crop_root
        self.transform = transform
        self.classes = classes
        self.class_to_index = {name: index for index, name in enumerate(classes)}
        self.entries = [
            entry
            for entry in manifest.entries
            if entry.waste_category in self.class_to_index
        ]
        excluded_count = len(manifest.entries) - len(self.entries)
        if excluded_count:
            logger.info(
                json.dumps(
                    {
                        "event": "classification_unsupported_labels_excluded",
                        "count": excluded_count,
                        "labels": ["organic"],
                    }
                )
            )
        self.targets = [
            self.class_to_index[entry.waste_category] for entry in self.entries
        ]

    def __len__(self) -> int:
        return len(self.entries)

    def __getitem__(self, index: int) -> tuple[Tensor, int]:
        entry = self.entries[index]
        image_path = self.crop_root / entry.crop_path
        with Image.open(image_path) as image:
            rgb_image = image.convert("RGB")
        return self.transform(rgb_image), self.targets[index]


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _validate_cpu_device(device: str) -> torch.device:
    selected_device = torch.device(device)
    if selected_device.type != "cpu":
        raise ValueError("This training and evaluation pipeline supports CPU only.")
    return selected_device


def _make_dataset(
    manifest: CropManifest,
    *,
    crop_root: Path,
    train: bool,
    classes: tuple[str, ...],
) -> _CropDataset:
    dataset = _CropDataset(
        manifest,
        crop_root=crop_root,
        transform=get_transforms(train=train),
        classes=classes,
    )
    if not dataset:
        raise ValueError("The manifest contains no crops for the configured classes.")
    return dataset


def _validate_class_coverage(
    dataset: _CropDataset,
    *,
    split_name: str,
    minimum_per_class: int,
) -> Counter[int]:
    counts = Counter(dataset.targets)
    insufficient = {
        dataset.classes[index]: counts.get(index, 0)
        for index in range(len(dataset.classes))
        if counts.get(index, 0) < minimum_per_class
    }
    if insufficient:
        raise ValueError(
            f"{split_name} split needs at least {minimum_per_class} crops "
            f"per class: {insufficient}"
        )
    return counts


def _evaluate_epoch(
    model: WasteClassifier,
    data_loader: DataLoader[tuple[Tensor, Tensor]],
    *,
    device: torch.device,
    criterion: nn.Module,
) -> tuple[float, float]:
    model.eval()
    loss_sum = 0.0
    correct = 0
    total = 0
    with torch.inference_mode():
        for images, labels in data_loader:
            images = images.to(device)
            labels = labels.to(device)
            logits = model(images)
            loss_sum += float(criterion(logits, labels).item()) * labels.size(0)
            correct += int((logits.argmax(dim=1) == labels).sum().item())
            total += labels.size(0)
    if total == 0:
        raise ValueError("Validation split contains no supported crops.")
    return loss_sum / total, correct / total


def train_model(
    train_manifest: CropManifest,
    val_manifest: CropManifest,
    epochs: int = 10,
    batch_size: int = 32,
    lr: float = 1e-3,
    device: str = "cpu",
    seed: int = 42,
    *,
    crop_root: Path = DEFAULT_CROP_ROOT,
    model: WasteClassifier | None = None,
    patience: int = 3,
    num_workers: int = DEFAULT_NUM_WORKERS,
) -> tuple[WasteClassifier, list[dict[str, float]]]:
    """Train only the frozen EfficientNet-B0 head and early-stop on validation.

    The independent test manifest is intentionally not accepted by this API.
    Weighted sampling and weighted cross entropy are enabled only when the
    training-class max/min frequency exceeds 2:1. RandAugment is applied to
    each training image and MixUp(alpha=0.2) is applied to each training batch.
    The frozen feature extractor is not subject to training-mode statistics.
    """
    selected_device = _validate_cpu_device(device)
    if epochs < 1 or batch_size < 1 or lr <= 0 or patience < 1 or num_workers < 0:
        raise ValueError(
            "epochs, batch_size, lr, and patience must be positive; "
            "num_workers cannot be negative."
        )
    _set_seed(seed)

    classifier = model or WasteClassifier()
    classes = tuple(classifier.classes)
    if len(classes) < 2 or any(
        category not in ALL_WASTE_CATEGORIES for category in classes
    ):
        raise ValueError("The classifier classes must be waste ontology categories.")
    classifier.to(selected_device)

    train_data = _make_dataset(
        train_manifest,
        crop_root=crop_root,
        train=True,
        classes=classes,
    )
    val_data = _make_dataset(
        val_manifest,
        crop_root=crop_root,
        train=False,
        classes=classes,
    )
    train_counts = _validate_class_coverage(
        train_data, split_name="train", minimum_per_class=1
    )
    val_counts = _validate_class_coverage(
        val_data, split_name="validation", minimum_per_class=1
    )
    logger.info(
        json.dumps(
            {
                "event": "classification_dataset_loaded",
                "train_samples": len(train_data),
                "validation_samples": len(val_data),
                "train_class_counts": {
                    classes[index]: train_counts.get(index, 0)
                    for index in range(len(classes))
                },
                "validation_class_counts": {
                    classes[index]: val_counts.get(index, 0)
                    for index in range(len(classes))
                },
                "excluded_organic": True,
            }
        )
    )

    min_count = min(train_counts.values())
    max_count = max(train_counts.values())
    imbalanced = max_count / min_count > 2
    sampler = None
    if imbalanced:
        per_sample_weights = [
            1.0 / train_counts[target] for target in train_data.targets
        ]
        sampler = WeightedRandomSampler(
            per_sample_weights,
            num_samples=len(train_data),
            replacement=True,
            generator=torch.Generator().manual_seed(seed),
        )
    train_loader: DataLoader[tuple[Tensor, Tensor]] = DataLoader(
        train_data,
        batch_size=batch_size,
        shuffle=sampler is None,
        sampler=sampler,
        num_workers=num_workers,
        persistent_workers=num_workers > 0,
        generator=torch.Generator().manual_seed(seed),
    )
    val_loader: DataLoader[tuple[Tensor, Tensor]] = DataLoader(
        val_data,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        persistent_workers=num_workers > 0,
    )

    class_weights = None
    if imbalanced:
        total_samples = sum(train_counts.values())
        class_weights = torch.tensor(
            [
                total_samples / (len(classes) * train_counts[index])
                for index in range(len(classes))
            ],
            dtype=torch.float32,
            device=selected_device,
        )
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.AdamW(
        classifier.backbone.classifier[1].parameters(),
        lr=lr,
    )
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=lr,
        epochs=epochs,
        steps_per_epoch=len(train_loader),
    )

    history: list[dict[str, float]] = []
    best_val_accuracy = -1.0
    best_state: dict[str, Tensor] | None = None
    epochs_without_improvement = 0
    for epoch in range(1, epochs + 1):
        started = time.perf_counter()
        classifier.train()
        train_loss_sum = 0.0
        train_correct = 0.0
        train_total = 0
        for images, labels in train_loader:
            images = images.to(selected_device)
            labels = labels.to(selected_device)
            mix_lambda = float(np.random.beta(MIXUP_ALPHA, MIXUP_ALPHA))
            mixed_indices = torch.randperm(
                images.size(0), device=selected_device
            )
            mixed_images = (
                mix_lambda * images
                + (1.0 - mix_lambda) * images[mixed_indices]
            )
            optimizer.zero_grad(set_to_none=True)
            logits = classifier(mixed_images)
            loss = (
                mix_lambda * criterion(logits, labels)
                + (1.0 - mix_lambda)
                * criterion(logits, labels[mixed_indices])
            )
            loss.backward()
            optimizer.step()
            scheduler.step()
            train_loss_sum += float(loss.item()) * labels.size(0)
            batch_predictions = logits.argmax(dim=1)
            train_correct += mix_lambda * float(
                (batch_predictions == labels).sum().item()
            )
            train_correct += (1.0 - mix_lambda) * float(
                (batch_predictions == labels[mixed_indices]).sum().item()
            )
            train_total += labels.size(0)

        if train_total == 0:
            raise ValueError("Training split contains no supported crops.")
        val_loss, val_accuracy = _evaluate_epoch(
            classifier,
            val_loader,
            device=selected_device,
            criterion=criterion,
        )
        current_lr = float(optimizer.param_groups[0]["lr"])
        epoch_metrics = {
            "epoch": float(epoch),
            "train_loss": train_loss_sum / train_total,
            "train_acc": train_correct / train_total,
            "val_loss": val_loss,
            "val_acc": val_accuracy,
            "lr": current_lr,
            "time_s": time.perf_counter() - started,
        }
        history.append(epoch_metrics)
        logger.info(
            json.dumps(
                {
                    "event": "classification_training_epoch",
                    **epoch_metrics,
                }
            )
        )

        if val_accuracy > best_val_accuracy:
            best_val_accuracy = val_accuracy
            best_state = {
                name: tensor.detach().cpu().clone()
                for name, tensor in classifier.state_dict().items()
            }
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
        if epochs_without_improvement >= patience:
            logger.info(
                json.dumps(
                    {
                        "event": "classification_early_stopping",
                        "epoch": epoch,
                        "best_val_accuracy": best_val_accuracy,
                        "patience": patience,
                    }
                )
            )
            break

    if best_state is None:
        raise RuntimeError("Training finished without a validation checkpoint.")
    classifier.load_state_dict(best_state, strict=True)
    classifier.to(selected_device)
    classifier.eval()
    return classifier, history


def evaluate(
    model: WasteClassifier,
    manifest: CropManifest,
    device: str = "cpu",
    *,
    crop_root: Path = DEFAULT_CROP_ROOT,
    output_dir: Path | None = None,
    split_name: str = "evaluation",
    num_workers: int = DEFAULT_NUM_WORKERS,
) -> EvaluationResult:
    """Measure top-1/top-3, confusion, and per-class metrics on one named split."""
    selected_device = _validate_cpu_device(device)
    classes = tuple(model.classes)
    dataset = _make_dataset(
        manifest,
        crop_root=crop_root,
        train=False,
        classes=classes,
    )
    data_loader: DataLoader[tuple[Tensor, Tensor]] = DataLoader(
        dataset,
        batch_size=32,
        shuffle=False,
        num_workers=num_workers,
        persistent_workers=num_workers > 0,
    )
    model.to(selected_device)
    model.eval()
    true_labels: list[int] = []
    predicted_labels: list[int] = []
    top3_labels: list[list[int]] = []
    with torch.inference_mode():
        for images, labels in data_loader:
            logits = model(images.to(selected_device))
            k = min(3, len(classes))
            top_indices = logits.topk(k=k, dim=1).indices.cpu().tolist()
            top3_labels.extend(top_indices)
            predicted_labels.extend(logits.argmax(dim=1).cpu().tolist())
            true_labels.extend(labels.tolist())

    if not true_labels:
        raise ValueError("Evaluation split contains no supported crops.")
    labels_range = list(range(len(classes)))
    matrix = confusion_matrix(
        true_labels,
        predicted_labels,
        labels=labels_range,
    )
    report = classification_report(
        true_labels,
        predicted_labels,
        labels=labels_range,
        target_names=list(classes),
        output_dict=True,
        zero_division=0,
    )
    top1_accuracy = sum(
        actual == predicted
        for actual, predicted in zip(true_labels, predicted_labels)
    ) / len(true_labels)
    top3_accuracy = sum(
        actual in candidates
        for actual, candidates in zip(true_labels, top3_labels)
    ) / len(true_labels)
    result = EvaluationResult(
        accuracy_top1=top1_accuracy,
        accuracy_top3=top3_accuracy,
        confusion_matrix=matrix.tolist(),
        per_class_metrics={
            name: {
                "precision": float(report[name]["precision"]),
                "recall": float(report[name]["recall"]),
                "f1": float(report[name]["f1-score"]),
                "support": float(report[name]["support"]),
            }
            for name in classes
        },
        n_samples=len(true_labels),
        model_version=str(getattr(model, "model_version", MODEL_VERSION)),
        timestamp=datetime.now(timezone.utc),
        classes=list(classes),
    )

    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        report_path = output_dir / f"{split_name}_evaluation_report.json"
        report_path.write_text(result.model_dump_json(indent=2), encoding="utf-8")
        _save_confusion_matrix(result, output_dir / f"{split_name}_confusion_matrix.png")
    logger.info(
        json.dumps(
            {
                "event": "classification_evaluation_completed",
                "split": split_name,
                "n_samples": result.n_samples,
                "accuracy_top1": result.accuracy_top1,
                "accuracy_top3": result.accuracy_top3,
                "model_version": result.model_version,
            }
        )
    )
    return result


def _save_confusion_matrix(result: EvaluationResult, path: Path) -> None:
    """Render a labeled confusion-matrix PNG for the named evaluation split."""
    import matplotlib.pyplot as plt
    from sklearn.metrics import ConfusionMatrixDisplay

    figure, axis = plt.subplots(figsize=(9, 8))
    display = ConfusionMatrixDisplay(
        confusion_matrix=np.asarray(result.confusion_matrix),
        display_labels=result.classes,
    )
    display.plot(ax=axis, cmap="Blues", colorbar=False, xticks_rotation=45)
    axis.set_title(f"{result.model_version}: {result.accuracy_top1:.1%} top-1")
    figure.tight_layout()
    figure.savefig(path, dpi=160)
    plt.close(figure)
