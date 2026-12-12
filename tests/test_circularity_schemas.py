from __future__ import annotations

import importlib

import pytest
from pydantic import ValidationError

from backend.agents.circularity import (
    CircularityInput,
    CircularityMetrics,
    CircularityReport,
    compute_circularity,
)
from backend.agents.circularity.schemas import ALL_WASTE_FLOWS


def _input(flows: dict[str, float] | None = None) -> CircularityInput:
    return CircularityInput(
        period="2024-01",
        flows_kg=flows
        or {
            "recycled": 20,
            "landfilled": 30,
            "composted": 10,
            "incinerated_with_energy": 5,
            "disposed": 5,
        },
    )


def test_valid_all_flows():
    request = _input({flow: 1.0 for flow in ALL_WASTE_FLOWS})

    assert request.period == "2024-01"
    assert request.flows_kg["recycled"] == 1


def test_reject_negative_flow():
    with pytest.raises(ValidationError, match="cannot be negative"):
        _input({"recycled": -10, "landfilled": 10})


def test_reject_empty_flows():
    with pytest.raises(ValidationError):
        CircularityInput(period="2024-01", flows_kg={})


@pytest.mark.parametrize(
    "flows",
    [
        {"recycled": 10},
        {"landfilled": 10},
        {"composted": 5, "landfilled": 5},
    ],
)
def test_reject_missing_required_recycled_or_landfilled(flows):
    with pytest.raises(ValidationError, match="landfilled and recycled flows are required"):
        _input(flows)


def test_reject_zero_total_at_input():
    with pytest.raises(ValidationError, match="strictly positive"):
        _input({"recycled": 0, "landfilled": 0})


def test_reject_total_that_overflows_float():
    with pytest.raises(ValidationError, match="Total flows must be a finite number"):
        _input(
            {
                "recycled": 1.7e308,
                "landfilled": 1.7e308,
            }
        )


def test_reject_invalid_period():
    with pytest.raises(ValidationError):
        CircularityInput(
            period="2024-13",
            flows_kg={"recycled": 1, "landfilled": 0},
        )


def test_total_kg_is_sum_of_explicitly_reported_flows():
    report = compute_circularity(_input())

    assert report.metrics.total_kg == 70


def test_circularity_rates_follow_subset_ordering():
    report = compute_circularity(_input())
    metrics = report.metrics

    assert metrics.recycling_rate <= metrics.recovery_rate <= metrics.diversion_rate
    assert metrics.recycling_rate + metrics.landfill_rate <= 1.0


def test_rates_use_reported_total_and_recovery_formula():
    report = compute_circularity(
        _input(
            {
                "recycled": 20,
                "landfilled": 30,
                "composted": 10,
                "incinerated_with_energy": 5,
                "incinerated_without_energy": 5,
                "disposed": 5,
                "unknown": 5,
            }
        )
    )

    assert report.metrics.total_kg == 80
    assert report.metrics.recycling_rate == pytest.approx(20 / 80)
    assert report.metrics.recovery_rate == pytest.approx(35 / 80)
    assert report.metrics.landfill_rate == pytest.approx(30 / 80)
    assert report.metrics.diversion_rate == pytest.approx(50 / 80)


def test_missing_flow_is_partial_and_explicit_zero_is_not_missing():
    partial = compute_circularity(
        _input({"recycled": 5, "landfilled": 5, "composted": 0})
    )
    complete_flows = {flow: 0.0 for flow in ALL_WASTE_FLOWS}
    complete_flows.update(recycled=5, landfilled=5)
    complete = compute_circularity(_input(complete_flows))

    assert partial.data_quality == "partial"
    assert complete.data_quality == "complete"
    assert partial.metrics.recovery_rate == pytest.approx(0.5)


def test_weak_points_generate_documented_recommendations():
    report = compute_circularity(
        _input({"recycled": 1, "landfilled": 8, "composted": 1})
    )

    assert report.weak_points == [
        "Low recycling rate",
        "High landfill dependency",
        "Poor recovery",
    ]
    assert len(report.recommendations) == len(report.weak_points)
    assert all(report.recommendations)


def test_report_schema_version_and_non_synthetic_default():
    report = compute_circularity(_input())
    serialized = CircularityReport.model_validate_json(report.model_dump_json())

    assert serialized.schema_version == "1.0"
    assert serialized.is_synthetic is False


def test_compute_circularity_deterministic():
    request = _input()

    assert compute_circularity(request) == compute_circularity(request)


def test_metrics_reject_non_finite_rates():
    with pytest.raises(ValidationError):
        CircularityMetrics(
            recycling_rate=float("nan"),
            recovery_rate=0.5,
            landfill_rate=0.5,
            diversion_rate=0.5,
            total_kg=10,
            period="2024-01",
        )


@pytest.mark.parametrize("invalid_mass", [float("nan"), float("inf")])
def test_reject_non_finite_input_mass(invalid_mass):
    with pytest.raises(ValidationError, match="finite numbers"):
        _input({"recycled": invalid_mass, "landfilled": 1})


def test_thresholds_are_configurable_and_validated(monkeypatch):
    from backend.agents.circularity import rules

    monkeypatch.setenv("ECOAGENT_RECYCLING_WARN_THRESHOLD", "0.35")
    reloaded = importlib.reload(rules)
    assert reloaded.RECYCLING_WARN_THRESHOLD == 0.35

    monkeypatch.setenv("ECOAGENT_RECYCLING_WARN_THRESHOLD", "1.5")
    with pytest.raises(ValueError, match="ECOAGENT_RECYCLING_WARN_THRESHOLD"):
        importlib.reload(rules)

    monkeypatch.delenv("ECOAGENT_RECYCLING_WARN_THRESHOLD")
    importlib.reload(rules)
