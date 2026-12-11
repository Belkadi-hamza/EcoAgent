"""Agent 3: waste-image classification contracts and service entry point."""

from backend.agents.classification.schemas import (
    ClassificationRequest,
    ClassificationResult,
    ModelStatus,
)
from backend.agents.classification.service import classify_image

__all__ = [
    "classify_image",
    "ClassificationRequest",
    "ClassificationResult",
    "ModelStatus",
]
