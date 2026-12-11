import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest

from backend.agents.routing.geo import CASABLANCA_BBOX
from backend.agents.routing.schemas import RoutingRequest
from backend.agents.routing.synthetic import generate_synthetic_request

ROOT = Path(__file__).resolve().parents[1]


def test_generator_deterministic():
    first = generate_synthetic_request(seed=42)
    second = generate_synthetic_request(seed=42)

    assert first.model_dump_json() == second.model_dump_json()


def test_generator_seed_changes_output():
    first = generate_synthetic_request(seed=42)
    second = generate_synthetic_request(seed=43)

    assert [(point.lat, point.lon) for point in first.points] != [
        (point.lat, point.lon) for point in second.points
    ]


def test_generator_large_n_points():
    request = generate_synthetic_request(n_points=500, seed=42)
    coordinates = {(point.lat, point.lon) for point in request.points}

    assert len(request.points) == 500
    assert len(coordinates) == 500


def test_all_points_in_bbox_for_100_runs():
    south, west, north, east = CASABLANCA_BBOX

    for seed in range(100):
        request = generate_synthetic_request(seed=seed)
        assert all(
            south <= point.lat <= north and west <= point.lon <= east
            for point in request.points
        )


def test_depot_is_centroid():
    request = generate_synthetic_request()
    south, west, north, east = CASABLANCA_BBOX

    assert request.depot.lat == pytest.approx((south + north) / 2, abs=0.001)
    assert request.depot.lon == pytest.approx((west + east) / 2, abs=0.001)


def test_priorities_distribution():
    request = generate_synthetic_request(n_points=1000, n_vehicles=40, seed=42)
    counts = Counter(point.priority for point in request.points)
    expected_shares = {"high": 0.10, "normal": 0.70, "low": 0.20}

    for priority, expected_share in expected_shares.items():
        assert counts[priority] / len(request.points) == pytest.approx(expected_share, abs=0.05)


def test_capacity_feasible_by_default():
    request = generate_synthetic_request()

    assert sum(point.expected_kg for point in request.points) < sum(
        vehicle.capacity_kg for vehicle in request.vehicles
    )


def test_data_source_synthetic_propagated():
    request = generate_synthetic_request()

    assert request.data_source == "synthetic"
    assert request.is_synthetic is True


def test_cli_writes_file_and_output_is_validated(tmp_path):
    output_path = tmp_path / "synthetic" / "routing_demo.json"
    completed = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "generate_routing_demo.py"),
            "--out",
            str(output_path),
        ],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )

    assert output_path.is_file()
    assert "Wrote 50 synthetic points" in completed.stdout
    request = RoutingRequest.model_validate_json(output_path.read_text(encoding="utf-8"))
    assert len(request.points) == 50
    assert request.data_source == "synthetic"
    assert request.is_synthetic is True
