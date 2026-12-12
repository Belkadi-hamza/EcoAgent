"""Pydantic contracts for waste-image classification requests and results."""

from __future__ import annotations

import base64
import binascii
import math
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from backend.agents.classification.thresholds import REVIEW_THRESHOLD

MAX_IMAGE_BYTES = 10 * 1024 * 1024

WasteCategory = Literal[
    "glass",
    "paper",
    "cardboard",
    "plastic",
    "metal",
    "organic",
    "trash",
    "unknown",
]
ALL_WASTE_CATEGORIES: tuple[WasteCategory, ...] = (
    "glass",
    "paper",
    "cardboard",
    "plastic",
    "metal",
    "organic",
    "trash",
    "unknown",
)


class ModelStatus(StrEnum):
    """Availability state of a trained classifier in the application runtime."""

    READY = "ready"
    MISSING = "missing"
    STALE = "stale"


class ClassificationRequest(BaseModel):
    """Input image encoded as base64; decoded image payload is limited to 10 MiB."""

    model_config = ConfigDict(extra="forbid")

    image_base64: str = Field(min_length=1)
    request_id: str | None = None
    source_hint: str | None = None

    @field_validator("image_base64")
    @classmethod
    def validate_image_base64(cls, value: str) -> str:
        max_encoded_length = 4 * math.ceil(MAX_IMAGE_BYTES / 3)
        if len(value) > max_encoded_length:
            raise ValueError("Encoded image exceeds the 10 MiB decoded-size limit.")
        try:
            decoded = base64.b64decode(value, validate=True)
        except (binascii.Error, ValueError) as exc:
            raise ValueError("image_base64 must contain valid standard base64 data.") from exc
        if not decoded:
            raise ValueError("image_base64 must not decode to an empty image.")
        if len(decoded) > MAX_IMAGE_BYTES:
            raise ValueError("Decoded image exceeds the 10 MiB size limit.")
        return value


class ClassPrediction(BaseModel):
    """One waste-category prediction with a model confidence between zero and one."""

    model_config = ConfigDict(extra="forbid")

    category: WasteCategory
    confidence: float = Field(ge=0, le=1)


class ClassificationResult(BaseModel):
    """Top-three classifier output with review decision and dataset provenance."""

    model_config = ConfigDict(extra="forbid")

    predictions: list[ClassPrediction] = Field(min_length=1, max_length=3)
    top_category: WasteCategory
    top_confidence: float = Field(ge=0, le=1)
    needs_review: bool
    review_threshold: float = Field(ge=0, le=1, default=REVIEW_THRESHOLD)
    model_version: str = Field(min_length=1)
    trained_classes: list[WasteCategory]
    missing_classes: list[WasteCategory]
    dataset_provenance: Literal["trashnet_v1", "taco_v1", "demo_subset"]
    is_synthetic: bool
    schema_version: str = "1.0"

    @field_validator("predictions", mode="before")
    @classmethod
    def sort_predictions(cls, value: Any) -> Any:
        if isinstance(value, list):
            return sorted(
                value,
                key=lambda prediction: (
                    prediction.get("confidence", -1)
                    if isinstance(prediction, dict)
                    else getattr(prediction, "confidence", -1)
                ),
                reverse=True,
            )
        return value

    @model_validator(mode="after")
    def validate_prediction_consistency(self) -> ClassificationResult:
        trained = set(self.trained_classes)
        missing = set(self.missing_classes)
        all_categories = set(ALL_WASTE_CATEGORIES)
        if not trained or len(trained) != len(self.trained_classes):
            raise ValueError(
                "trained_classes must be non-empty and contain no duplicates."
            )
        if len(missing) != len(self.missing_classes) or trained & missing:
            raise ValueError(
                "missing_classes must be unique and disjoint from trained_classes."
            )
        if trained | missing != all_categories:
            raise ValueError(
                "trained_classes and missing_classes must cover the waste ontology."
            )
        if any(prediction.category not in trained for prediction in self.predictions):
            raise ValueError("Predictions must use categories present in trained_classes.")
        if sum(prediction.confidence for prediction in self.predictions) > 1.01:
            raise ValueError("The sum of top prediction confidences must not exceed 1.01.")
        first_prediction = self.predictions[0]
        if self.top_category != first_prediction.category:
            raise ValueError("top_category must match the highest-confidence prediction.")
        if not math.isclose(self.top_confidence, first_prediction.confidence, abs_tol=1e-6):
            raise ValueError("top_confidence must match the highest-confidence prediction.")
        expected_review = self.top_confidence < self.review_threshold
        if self.needs_review != expected_review:
            raise ValueError("needs_review must match top_confidence and review_threshold.")
        return self
