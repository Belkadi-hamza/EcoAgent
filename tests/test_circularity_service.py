from __future__ import annotations

import pytest

from backend.agents.circularity import CircularityInput, compute_circularity


def _compute(flows: dict[str, float]):
    return compute_circularity(
        CircularityInput(period="2024-01", flows_kg=flows)
    )


def test_all_recycled():
    report = _compute({"recycled": 100, "landfilled": 0})

    assert report.metrics.recycling_rate == 1.0
    assert report.metrics.landfill_rate == 0.0
    assert report.metrics.recovery_rate == 1.0
    assert report.metrics.diversion_rate == 1.0
    assert report.weak_points == []
    assert report.recommendations == []


def test_all_landfilled():
    report = _compute({"recycled": 0, "landfilled": 100})

    assert report.metrics.recycling_rate == 0.0
    assert report.metrics.landfill_rate == 1.0
    assert "High landfill dependency" in report.weak_points


def test_mixed_flows_have_expected_rates():
    report = _compute(
        {
            "recycled": 20,
            "landfilled": 30,
            "composted": 10,
            "incinerated_with_energy": 5,
            "incinerated_without_energy": 15,
            "disposed": 10,
            "unknown": 10,
        }
    )

    assert report.metrics.total_kg == 100
    assert report.metrics.recycling_rate == pytest.approx(0.20)
    assert report.metrics.recovery_rate == pytest.approx(0.35)
    assert report.metrics.landfill_rate == pytest.approx(0.30)
    assert report.metrics.diversion_rate == pytest.approx(0.70)


def test_weak_points_are_triggered_by_configured_defaults():
    report = _compute({"recycled": 10, "landfilled": 70, "disposed": 20})

    assert report.weak_points == [
        "Low recycling rate",
        "High landfill dependency",
        "Poor recovery",
    ]


def test_recommendations_are_nonempty_when_weak_points_exist():
    report = _compute({"recycled": 10, "landfilled": 70, "disposed": 20})

    assert report.weak_points
    assert report.recommendations
    assert len(report.recommendations) == len(report.weak_points)
