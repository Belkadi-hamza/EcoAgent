"""Versioned HTTP endpoints for the trained waste-image classifier."""

from __future__ import annotations

import asyncio
import logging
import time
import uuid

from fastapi import APIRouter, FastAPI, HTTPException, Request
from pydantic import ValidationError

from backend.agents.classification.model import CLASS_NAMES, MODEL_VERSION
from backend.agents.classification.schemas import (
    ALL_WASTE_CATEGORIES,
    ClassificationRequest,
    ClassificationResult,
)
from backend.agents.classification.service import (
    MODEL_PATH,
    classify_image,
    get_classifier_metadata,
    initialize_classifier_runtime,
)
from backend.agents.classification.thresholds import REVIEW_THRESHOLD

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/v1/classification", tags=["classification"])
INFERENCE_TIMEOUT_SECONDS = 5.0


@router.post("/classify", response_model=ClassificationResult)
async def classify(request: ClassificationRequest, http_request: Request) -> ClassificationResult:
    """Classify a single image; decode errors are 422 and absent models are 503."""
    request_id = (
        request.request_id
        or http_request.headers.get("X-Request-ID")
        or str(uuid.uuid4())
    )
    request = request.model_copy(update={"request_id": request_id})
    started = time.perf_counter()
    try:
        result = await asyncio.wait_for(
            asyncio.to_thread(classify_image, request),
            timeout=INFERENCE_TIMEOUT_SECONDS,
        )
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=503,
            detail="Classification model is unavailable.",
        ) from exc
    except ValidationError as exc:
        raise HTTPException(
            status_code=422,
            detail="Invalid or corrupt image payload.",
        ) from exc
    except TimeoutError as exc:
        raise HTTPException(
            status_code=503,
            detail="Classification inference exceeded the 5 second time limit.",
        ) from exc

    logger.info(
        "classification_api_request_completed",
        extra={
            "request_id": request_id,
            "latency_ms": round((time.perf_counter() - started) * 1000, 2),
            "top_category": result.top_category,
            "top_confidence": result.top_confidence,
            "needs_review": result.needs_review,
        },
    )
    return result


@router.get("/health")
def classification_health() -> dict[str, object]:
    """Report checkpoint readiness without failing the overall app health."""
    metadata = get_classifier_metadata(MODEL_PATH)
    if metadata is None:
        return {
            "status": "unavailable",
            "model_version": None,
            "accuracy": None,
            "trained_at": None,
        }
    return {
        "status": "ready",
        "model_version": metadata.get("model_version", MODEL_VERSION),
        "accuracy": metadata.get("test_accuracy"),
        "trained_at": metadata.get("trained_at"),
    }


@router.get("/info")
def classification_info() -> dict[str, object]:
    """Expose the deployed label set and configured provenance/review policy."""
    metadata = get_classifier_metadata(MODEL_PATH)
    nested_metadata = metadata.get("metadata", {}) if metadata else {}
    trained_classes = list(nested_metadata.get("classes", CLASS_NAMES))
    return {
        "classes": trained_classes,
        "trained_classes": trained_classes,
        "missing_classes": [
            category
            for category in ALL_WASTE_CATEGORIES
            if category not in trained_classes
        ],
        "dataset_provenance": nested_metadata.get(
            "dataset_provenance", "taco_v1"
        ),
        "review_threshold": REVIEW_THRESHOLD,
        "model_version": metadata.get("model_version") if metadata else None,
    }


def load_classification_runtime(app: FastAPI) -> bool:
    """Preload model at FastAPI startup when available; leave health API usable."""
    ready = initialize_classifier_runtime(MODEL_PATH)
    app.state.classification_model_ready = ready
    return ready
