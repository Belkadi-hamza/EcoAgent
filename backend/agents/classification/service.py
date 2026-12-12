"""Model lifecycle and CPU inference service for waste-image classification."""

from __future__ import annotations

import base64
import binascii
import io
import logging
import threading
import warnings
from pathlib import Path
from typing import Any

import torch
from PIL import Image, UnidentifiedImageError
from pydantic import ValidationError

from backend.agents.classification.model import (
    MODEL_VERSION,
    WasteClassifier,
    get_transforms,
    load_model,
)
from backend.agents.classification.schemas import (
    ALL_WASTE_CATEGORIES,
    ClassificationRequest,
    ClassificationResult,
)
from backend.agents.classification.thresholds import REVIEW_THRESHOLD

logger = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parents[3]
MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "classification"
    / "waste_efficientnet_b0_v2.pt"
)

_MODEL_LOCK = threading.Lock()
_MODEL_CACHE: WasteClassifier | None = None
_MODEL_METADATA: dict[str, Any] | None = None
_MODEL_CACHE_PATH: Path | None = None
_MODEL_CACHE_MTIME_NS: int | None = None


def clear_model_cache() -> None:
    """Clear the process-wide model cache, primarily for isolated API tests."""
    global _MODEL_CACHE, _MODEL_METADATA, _MODEL_CACHE_PATH, _MODEL_CACHE_MTIME_NS
    with _MODEL_LOCK:
        _MODEL_CACHE = None
        _MODEL_METADATA = None
        _MODEL_CACHE_PATH = None
        _MODEL_CACHE_MTIME_NS = None


def load_classifier_runtime(
    path: Path | None = None,
) -> tuple[WasteClassifier, dict[str, Any]]:
    """Load/cache the trained CPU checkpoint; raise clearly if it is unavailable."""
    global _MODEL_CACHE, _MODEL_METADATA, _MODEL_CACHE_PATH, _MODEL_CACHE_MTIME_NS
    path = path or MODEL_PATH
    resolved_path = path.resolve()
    if not resolved_path.is_file():
        raise FileNotFoundError(f"Classification model not found: {resolved_path}")
    mtime_ns = resolved_path.stat().st_mtime_ns
    with _MODEL_LOCK:
        if (
            _MODEL_CACHE is not None
            and _MODEL_METADATA is not None
            and _MODEL_CACHE_PATH == resolved_path
            and _MODEL_CACHE_MTIME_NS == mtime_ns
        ):
            return _MODEL_CACHE, _MODEL_METADATA
        model, metadata = load_model(resolved_path)
        _MODEL_CACHE = model
        _MODEL_METADATA = metadata
        _MODEL_CACHE_PATH = resolved_path
        _MODEL_CACHE_MTIME_NS = mtime_ns
        logger.info(
            "classification_model_loaded",
            extra={
                "model_path": str(resolved_path),
                "model_version": metadata.get("model_version", MODEL_VERSION),
            },
        )
        return model, metadata


def initialize_classifier_runtime(path: Path | None = None) -> bool:
    """Preload a present checkpoint at application startup.

    An absent checkpoint leaves the health endpoint operational and classification
    unavailable (503); malformed checkpoints still fail startup explicitly.
    """
    path = path or MODEL_PATH
    if not path.is_file():
        logger.warning(
            "classification_model_unavailable",
            extra={"model_path": str(path), "reason": "checkpoint_missing"},
        )
        return False
    load_classifier_runtime(path)
    return True


def get_classifier_metadata(path: Path | None = None) -> dict[str, Any] | None:
    """Return checkpoint metadata or ``None`` when the model file is absent."""
    try:
        _, metadata = load_classifier_runtime(path)
    except FileNotFoundError:
        return None
    return metadata


def _invalid_image_error(
    request: ClassificationRequest, reason: str
) -> ValidationError:
    return ValidationError.from_exception_data(
        "ClassificationRequest",
        [
            {
                "type": "value_error",
                "loc": ("image_base64",),
                "input": request.image_base64,
                "ctx": {"error": ValueError(reason)},
            }
        ],
    )


def _decode_image(request: ClassificationRequest) -> Image.Image:
    try:
        encoded = base64.b64decode(request.image_base64, validate=True)
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(encoded)) as source_image:
                source_image.load()
                return source_image.convert("RGB")
    except (
        binascii.Error,
        ValueError,
        OSError,
        UnidentifiedImageError,
        Image.DecompressionBombError,
        Image.DecompressionBombWarning,
    ) as exc:
        raise _invalid_image_error(
            request, "image_base64 must contain a supported, valid image."
        ) from exc


def classify_image(request: ClassificationRequest) -> ClassificationResult:
    """Run deterministic CPU inference and return calibrated-review metadata.

    Images are base64-decoded and fully decoded by Pillow before applying the
    ImageNet EfficientNet-B0 evaluation transform (resize 256, center crop 224,
    ImageNet normalization). The model is loaded lazily at first use unless the
    FastAPI lifespan preloaded it. The top-three softmax scores are returned;
    predictions below the configured review threshold are routed for manual
    triage. Corrupt image data raises Pydantic ``ValidationError`` and a missing
    checkpoint raises ``FileNotFoundError`` for the API layer to map to 422/503.
    """
    model, metadata = load_classifier_runtime()
    image = _decode_image(request)
    transform = get_transforms(train=False)
    image_tensor = transform(image).unsqueeze(0)
    model.eval()
    with torch.inference_mode():
        probabilities = torch.softmax(model(image_tensor), dim=1)[0]
        top_count = min(3, len(model.classes))
        confidence_values, class_indices = torch.topk(probabilities, k=top_count)

    predictions = [
        {
            "category": model.classes[int(class_index)],
            "confidence": float(confidence),
        }
        for confidence, class_index in zip(
            confidence_values.tolist(), class_indices.tolist()
        )
    ]
    top_prediction = predictions[0]
    top_confidence = top_prediction["confidence"]
    dataset_provenance = metadata.get("metadata", {}).get(
        "dataset_provenance", "taco_v1"
    )
    if dataset_provenance not in {"trashnet_v1", "taco_v1", "demo_subset"}:
        raise ValueError(f"Unsupported classifier dataset provenance: {dataset_provenance}")
    result = ClassificationResult(
        predictions=predictions,
        top_category=top_prediction["category"],
        top_confidence=top_confidence,
        needs_review=top_confidence < REVIEW_THRESHOLD,
        review_threshold=REVIEW_THRESHOLD,
        model_version=str(metadata.get("model_version", MODEL_VERSION)),
        trained_classes=list(model.classes),
        missing_classes=[
            category
            for category in ALL_WASTE_CATEGORIES
            if category not in model.classes
        ],
        dataset_provenance=dataset_provenance,
        is_synthetic=bool(metadata.get("metadata", {}).get("is_synthetic", False)),
    )
    logger.info(
        "classification_inference_completed",
        extra={
            "request_id": request.request_id,
            "top_category": result.top_category,
            "top_confidence": result.top_confidence,
            "needs_review": result.needs_review,
        },
    )
    return result
