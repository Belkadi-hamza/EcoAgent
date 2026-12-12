"""Pure rule-based circularity calculations; no dataset or model is used."""

from __future__ import annotations

from backend.agents.circularity.rules import (
    LANDFILL_WARN_THRESHOLD,
    RECOVERY_WARN_THRESHOLD,
    RECYCLING_WARN_THRESHOLD,
)
from backend.agents.circularity.schemas import (
    ALL_WASTE_FLOWS,
    CircularityInput,
    CircularityMetrics,
    CircularityReport,
)

_RECOMMENDATIONS: dict[str, str] = {
    "Low recycling rate": (
        "Audit recyclable materials in the reported waste stream and improve "
        "source separation and collection access."
    ),
    "High landfill dependency": (
        "Identify feasible reuse, recycling, composting, or energy-recovery "
        "routes before landfilling."
    ),
    "Poor recovery": (
        "Assess separate collection and locally permitted recovery capacity "
        "for recyclable and compostable materials."
    ),
}


def compute_circularity(input: CircularityInput) -> CircularityReport:
    """Calculate circularity ratios from explicitly reported flow masses.

    For the supplied flows, ``total_kg = sum(flows_kg.values())``.
    ``recycling_rate = recycled / total_kg``;
    ``recovery_rate = (recycled + composted + incinerated_with_energy) / total_kg``;
    ``landfill_rate = landfilled / total_kg``; and
    ``diversion_rate = 1 - landfill_rate``.

    The denominator is the sum of reported flow masses. Omitted flow keys are
    not assigned zero: ratios are over the reported subset and the returned
    ``data_quality`` is ``partial``. An explicit zero remains a reported value.
    Because recycling is included in recovery and recovered mass is diverted,
    ``recycling_rate <= recovery_rate <= diversion_rate``. Rates are overlapping
    indicators and are not expected to sum to one.
    """
    flows = input.flows_kg
    total_kg = sum(flows.values())
    recycling_kg = flows["recycled"]
    recovery_kg = sum(
        flows.get(flow, 0.0)
        for flow in (
            "recycled",
            "composted",
            "incinerated_with_energy",
        )
    )
    landfill_kg = flows["landfilled"]

    recycling_rate = recycling_kg / total_kg
    recovery_rate = recovery_kg / total_kg
    landfill_rate = landfill_kg / total_kg
    diversion_rate = 1.0 - landfill_rate

    metrics = CircularityMetrics(
        recycling_rate=recycling_rate,
        recovery_rate=recovery_rate,
        landfill_rate=landfill_rate,
        diversion_rate=diversion_rate,
        total_kg=total_kg,
        period=input.period,
    )
    weak_points: list[str] = []
    if recycling_rate < RECYCLING_WARN_THRESHOLD:
        weak_points.append("Low recycling rate")
    if landfill_rate > LANDFILL_WARN_THRESHOLD:
        weak_points.append("High landfill dependency")
    if recovery_rate < RECOVERY_WARN_THRESHOLD:
        weak_points.append("Poor recovery")

    return CircularityReport(
        metrics=metrics,
        weak_points=weak_points,
        recommendations=[
            _RECOMMENDATIONS[weak_point] for weak_point in weak_points
        ],
        data_quality=(
            "complete"
            if set(flows) == set(ALL_WASTE_FLOWS)
            else "partial"
        ),
        is_synthetic=False,
    )
