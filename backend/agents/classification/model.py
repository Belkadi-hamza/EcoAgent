"""CPU-compatible EfficientNet-B0 transfer-learning model and checkpoint utilities.

The classifier uses ImageNet-v1 EfficientNet-B0 weights and freezes its
convolutional feature extractor. Only the replacement linear head is trainable.
This project currently trains seven categories; ``organic`` remains in the
external waste ontology but is excluded until TACO provides enough examples.
The optional TrashNet fallback uses its six dataset-native classes.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Any, Sequence

import torch
from PIL import Image
from torch import Tensor, nn
from torchvision import transforms
from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0

CLASS_NAMES: tuple[str, ...] = (
    "glass",
    "paper",
    "cardboard",
    "plastic",
    "metal",
    "trash",
    "unknown",
)
MODEL_VERSION = "waste_efficientnet_b0_taco_v2"
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class _PILToTensor:
    """Convert RGB PIL pixels to CHW float tensors without NumPy ABI coupling."""

    def __call__(self, image: Image.Image) -> Tensor:
        rgb_image = image.convert("RGB")
        width, height = rgb_image.size
        pixel_bytes = bytearray(rgb_image.tobytes())
        tensor = torch.frombuffer(pixel_bytes, dtype=torch.uint8)
        tensor = tensor.view(height, width, 3).permute(2, 0, 1)
        return tensor.to(dtype=torch.float32).div_(255.0)


class WasteClassifier(nn.Module):
    """ImageNet-pretrained EfficientNet-B0 with a frozen feature extractor."""

    def __init__(
        self,
        n_classes: int = len(CLASS_NAMES),
        *,
        weights: EfficientNet_B0_Weights | None = (
            EfficientNet_B0_Weights.IMAGENET1K_V1
        ),
        classes: Sequence[str] = CLASS_NAMES,
    ) -> None:
        super().__init__()
        if n_classes < 2:
            raise ValueError("n_classes must be at least 2.")
        if len(classes) != n_classes:
            raise ValueError("The number of class names must match n_classes.")
        if len(set(classes)) != len(classes):
            raise ValueError("Class names must be unique.")

        self.classes = tuple(classes)
        self.model_version = MODEL_VERSION
        self.backbone = efficientnet_b0(weights=weights)
        in_features = self.backbone.classifier[1].in_features
        self.backbone.classifier[1] = nn.Linear(in_features, n_classes)
        for parameter in self.backbone.parameters():
            parameter.requires_grad = False
        for parameter in self.backbone.classifier[1].parameters():
            parameter.requires_grad = True

    def train(self, mode: bool = True) -> WasteClassifier:
        """Set the model mode while keeping pretrained backbone batch norms frozen."""
        super().train(mode)
        self.backbone.features.eval()
        self.backbone.avgpool.eval()
        self.backbone.classifier[0].train(mode)
        self.backbone.classifier[1].train(mode)
        return self

    def forward(self, image_tensor: Tensor) -> Tensor:
        """Return unnormalized class logits for a batch of RGB image tensors."""
        return self.backbone(image_tensor)


def get_transforms(train: bool) -> transforms.Compose:
    """Build the prescribed ImageNet preprocessing and optional training augmentation."""
    operations: list[Any] = []
    if train:
        operations.extend(
            [
                transforms.RandomResizedCrop(224),
                transforms.RandomHorizontalFlip(),
                transforms.RandAugment(num_ops=2, magnitude=9),
                transforms.ColorJitter(0.2),
            ]
        )
    else:
        operations.extend([transforms.Resize(256), transforms.CenterCrop(224)])
    operations.extend(
        [
            _PILToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )
    return transforms.Compose(operations)


def save_model(model: WasteClassifier, path: Path, metadata: dict[str, Any]) -> None:
    """Persist a CPU state dict and auditable model/evaluation metadata atomically."""
    required_keys = {
        "val_accuracy",
        "test_accuracy",
        "model_version",
        "trained_at",
    }
    missing_keys = required_keys - metadata.keys()
    if missing_keys:
        raise ValueError(f"Checkpoint metadata is missing keys: {sorted(missing_keys)}")
    if str(metadata["model_version"]) == "":
        raise ValueError("model_version must not be empty.")

    checkpoint = {
        "state_dict": {
            key: value.detach().cpu()
            for key, value in model.state_dict().items()
        },
        "classes": list(model.classes),
        "val_accuracy": float(metadata["val_accuracy"]),
        "test_accuracy": float(metadata["test_accuracy"]),
        "model_version": str(metadata["model_version"]),
        "trained_at": str(metadata["trained_at"]),
        "metadata": metadata,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", delete=False
    ) as temporary_file:
        temporary_path = Path(temporary_file.name)
    try:
        torch.save(checkpoint, temporary_path)
        os.replace(temporary_path, path)
    except Exception:
        temporary_path.unlink(missing_ok=True)
        raise


def load_model(path: Path) -> tuple[WasteClassifier, dict[str, Any]]:
    """Load a persisted classifier on CPU without requesting ImageNet weights."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(checkpoint, dict):
        raise ValueError("Classifier checkpoint must be a mapping.")
    required_keys = {
        "state_dict",
        "classes",
        "val_accuracy",
        "test_accuracy",
        "model_version",
        "trained_at",
    }
    missing_keys = required_keys - checkpoint.keys()
    if missing_keys:
        raise ValueError(f"Classifier checkpoint is missing keys: {sorted(missing_keys)}")
    classes = tuple(str(name) for name in checkpoint["classes"])
    model = WasteClassifier(
        n_classes=len(classes),
        weights=None,
        classes=classes,
    )
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    model.model_version = str(checkpoint["model_version"])
    model.eval()
    return model, checkpoint
