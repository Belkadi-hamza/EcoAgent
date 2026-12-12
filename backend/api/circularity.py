"""Versioned HTTP endpoints for transparent circularity calculations."""

from __future__ import annotations

import logging
import time
import uuid

from fastapi import APIRouter, Request

from backend.agents.circularity.rules import (
    LANDFILL_WARN_THRESHOLD,
    RECOVERY_WARN_THRESHOLD,
    RECYCLING_WARN_THRESHOLD,
)
from backend.agents.circularity.schemas import (
    CircularityInput,
    CircularityReport,
)
from backend.agents.circularity.service import compute_circularity

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/v1/circularity", tags=["circularity"])


@router.post("/evaluate", response_model=CircularityReport)
def evaluate_circularity(
    payload: CircularityInput,
    request: Request,
) -> CircularityReport:
    """Calculate circularity metrics for the validated, user-supplied flows."""
    request_id = request.headers.get("x-request-id") or str(uuid.uuid4())
    started = time.perf_counter()
    report = compute_circularity(payload)
    latency_ms = round((time.perf_counter() - started) * 1000, 3)
    logger.info(
        "circularity_evaluation_completed",
        extra={
            "request_id": request_id,
            "latency_ms": latency_ms,
            "period": report.metrics.period,
            "total_kg": report.metrics.total_kg,
            "recycling_rate": report.metrics.recycling_rate,
            "data_quality": report.data_quality,
            "weak_points_count": len(report.weak_points),
        },
    )
    return report


@router.get("/health")
def circularity_health() -> dict[str, object]:
    """Expose calculator readiness and active warning thresholds."""
    return {
        "status": "ready",
        "schema_version": "1.0",
        "thresholds": {
            "recycling": RECYCLING_WARN_THRESHOLD,
            "landfill": LANDFILL_WARN_THRESHOLD,
            "recovery": RECOVERY_WARN_THRESHOLD,
        },
    }


@router.get("/thresholds")
def circularity_thresholds() -> dict[str, float]:
    """Return the active rule thresholds for operational transparency."""
    return {
        "recycling": RECYCLING_WARN_THRESHOLD,
        "landfill": LANDFILL_WARN_THRESHOLD,
        "recovery": RECOVERY_WARN_THRESHOLD,
    }
