"""Configurable warning thresholds for transparent circularity business rules.

Defaults are initial review triggers, not regulatory standards or calibrated
targets. Revisit them with local waste-management policy and validated,
representative operational data before using them for decisions.
"""

from __future__ import annotations

import math
import os


def _read_threshold(environment_variable: str, default: float) -> float:
    raw_value = os.getenv(environment_variable, str(default))
    try:
        threshold = float(raw_value)
    except ValueError as exc:
        raise ValueError(
            f"{environment_variable} must be a finite number between 0 and 1."
        ) from exc
    if not math.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError(f"{environment_variable} must be between 0 and 1.")
    return threshold


RECYCLING_WARN_THRESHOLD: float = _read_threshold(
    "ECOAGENT_RECYCLING_WARN_THRESHOLD", 0.20
)
LANDFILL_WARN_THRESHOLD: float = _read_threshold(
    "ECOAGENT_LANDFILL_WARN_THRESHOLD", 0.60
)
RECOVERY_WARN_THRESHOLD: float = _read_threshold(
    "ECOAGENT_RECOVERY_WARN_THRESHOLD", 0.30
)
