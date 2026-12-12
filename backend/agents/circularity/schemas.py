"""Pydantic contracts for user-provided waste flows and circularity metrics."""

from __future__ import annotations

import math
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

WasteFlow = Literal[
    "recycled",
    "composted",
    "incinerated_with_energy",
    "incinerated_without_energy",
    "landfilled",
    "disposed",
    "unknown",
]

ALL_WASTE_FLOWS: tuple[WasteFlow, ...] = (
    "recycled",
    "composted",
    "incinerated_with_energy",
    "incinerated_without_energy",
    "landfilled",
    "disposed",
    "unknown",
)


class CircularityInput(BaseModel):
    """Mass in kilograms by explicitly reported destination for one YYYY-MM period.

    An omitted key means that destination was not reported; an explicit zero
    means it was reported and measured at zero. At minimum, recycled and
    landfilled masses must be supplied to make the required rates calculable.
    """

    model_config = ConfigDict(extra="forbid")

    period: str = Field(pattern=r"^\d{4}-(0[1-9]|1[0-2])$")
    flows_kg: dict[WasteFlow, float]

    @field_validator("flows_kg")
    @classmethod
    def validate_flow_values(cls, flows: dict[WasteFlow, float]) -> dict[WasteFlow, float]:
        if any(not math.isfinite(value) for value in flows.values()):
            raise ValueError("Waste flow masses must be finite numbers")
        if any(value < 0 for value in flows.values()):
            raise ValueError("Waste flow masses cannot be negative")
        return flows

    @model_validator(mode="after")
    def validate_flows(self) -> CircularityInput:
        if "landfilled" not in self.flows_kg or "recycled" not in self.flows_kg:
            raise ValueError("landfilled and recycled flows are required")
        total_kg = sum(self.flows_kg.values())
        if not math.isfinite(total_kg):
            raise ValueError("Total flows must be a finite number")
        if total_kg <= 0:
            raise ValueError("Total flows must be strictly positive")
        return self


class CircularityMetrics(BaseModel):
    """Transparent ratios over the reported total mass, in kilograms."""

    model_config = ConfigDict(extra="forbid")

    recycling_rate: float = Field(ge=0, le=1, allow_inf_nan=False)
    recovery_rate: float = Field(ge=0, le=1, allow_inf_nan=False)
    landfill_rate: float = Field(ge=0, le=1, allow_inf_nan=False)
    diversion_rate: float = Field(ge=0, le=1, allow_inf_nan=False)
    total_kg: float = Field(gt=0, allow_inf_nan=False)
    period: str = Field(pattern=r"^\d{4}-(0[1-9]|1[0-2])$")


class CircularityReport(BaseModel):
    """Calculated metrics, rule-based guidance, and completeness metadata."""

    model_config = ConfigDict(extra="forbid")

    metrics: CircularityMetrics
    weak_points: list[str]
    recommendations: list[str]
    data_quality: Literal["complete", "partial", "unknown"]
    is_synthetic: bool = False
    schema_version: str = "1.0"
