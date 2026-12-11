"""Service boundary for future waste-image classification inference."""

from __future__ import annotations

import logging

from backend.agents.classification.schemas import ClassificationRequest, ClassificationResult

logger = logging.getLogger(__name__)


def classify_image(request: ClassificationRequest) -> ClassificationResult:
    """Classify a waste image after a model and licensed dataset are selected.

    The intended preprocessing pipeline decodes and validates the image,
    resizes it to 224×224 pixels, and normalizes channels with ImageNet mean
    and standard deviation. The target model is ResNet18 or EfficientNet-B0
    initialized with ImageNet transfer learning, then fine-tuned on a
    provenance-tracked waste dataset. The proposed default review threshold is
    0.70; it is configurable using ``ECOAGENT_REVIEW_THRESHOLD`` and must be
    calibrated on validation data before operational use.

    The eventual decoder must reject unsupported formats, oversized images,
    and corrupt image payloads with explicit errors. This skeleton validates
    base64 syntax and decoded payload size only; it does not decode image
    formats or make accuracy claims.

    Args:
        request: Validated base64 image request and optional source metadata.

    Raises:
        NotImplementedError: Until a licensed dataset, trained model, and
            separately evaluated inference pipeline are implemented.
    """
    logger.info(
        "classification_requested",
        extra={
            "request_id": request.request_id,
            "encoded_image_chars": len(request.image_base64),
            "source_hint": request.source_hint,
        },
    )
    raise NotImplementedError(
        "Classifier not yet implemented — see docs/CLASSIFICATION_DESIGN.md"
    )
