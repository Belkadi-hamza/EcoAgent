"""Review-confidence threshold configuration for waste classification.

The initial 0.70 value is a conservative operational proposal, not a calibrated
probability cutoff. Once a model and a separate validation set are available,
calibrate this threshold against class-wise errors and the desired manual-review
workload, then version and document the chosen value.
"""

from __future__ import annotations

import math
import os


def _read_review_threshold() -> float:
    raw_value = os.getenv("ECOAGENT_REVIEW_THRESHOLD", "0.70")
    try:
        threshold = float(raw_value)
    except ValueError as exc:
        raise ValueError(
            "ECOAGENT_REVIEW_THRESHOLD must be a number between 0 and 1."
        ) from exc
    if not math.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("ECOAGENT_REVIEW_THRESHOLD must be between 0 and 1.")
    return threshold


REVIEW_THRESHOLD: float = _read_review_threshold()
