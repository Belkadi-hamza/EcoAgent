from itertools import permutations
import time

import pytest

from backend.agents.routing.distances import build_distance_matrix
from backend.agents.routing.schemas import (
    CollectionPoint,
    Depot,
    RoutingRequest,
    RoutingResponse,
    Vehicle,
)
from backend.agents.routing.service import optimize_routes
from backend.agents.routing.synthetic import generate_synthetic_request


def _request(
    points: list[CollectionPoint],
    vehicles: list[Vehicle],
    *,
    depot: Depot | None = None,
) -> RoutingRequest:
    return RoutingRequest(
        depot=depot
        or Depot(id="depot", name="Synthetic depot", lat=33.57, lon=-7.60),
        points=points,
        vehicles=vehicles,
        data_source="synthetic",
    )


def _points(count: int, load_kg: float = 10.0) -> list[CollectionPoint]:
    return [
        CollectionPoint(
            id=f"point-{index}",
            name=f"Synthetic point {index}",
            lat=33.52 + (index % 10) * 0.008 + (index // 10) * 0.001,
            lon=-7.70 + (index // 10) * 0.02 + (index % 10) * 0.002,
            expected_kg=load_kg,
        )
        for index in range(count)
    ]


def test_simple_5_points_1_vehicle_matches_brute_force_optimum():
    points = _points(5)
    depot = Depot(id="depot", name="Synthetic depot", lat=33.56, lon=-7.61)
    request = _request(
        points,
        [Vehicle(id="vehicle-1", capacity_kg=100)],
        depot=depot,
    )
    matrix = build_distance_matrix(points, depot)
    expected_distance_m = min(
        matrix[0][order[0]]
        + sum(matrix[left][right] for left, right in zip(order, order[1:]))
        + matrix[order[-1]][0]
        for order in permutations(range(1, len(points) + 1))
    )

    response = optimize_routes(request)

    assert len(response.routes) == 1
    assert response.total_distance_km == pytest.approx(expected_distance_m / 1000)
    assert response.unassigned_points == []


def test_capacity_constraint_respected():
    request = _request(
        _points(12, load_kg=17.5),
        [
            Vehicle(id="vehicle-1", capacity_kg=70),
            Vehicle(id="vehicle-2", capacity_kg=70),
        ],
    )

    response = optimize_routes(request)

    vehicles_by_id = {vehicle.id: vehicle for vehicle in request.vehicles}
    for route in response.routes:
        assert route.total_load_kg <= vehicles_by_id[route.vehicle_id].capacity_kg
        assert route.total_load_kg == pytest.approx(
            sum(
                point.expected_kg
                for step in route.steps
                for point in request.points
                if point.id == step.point_id
            )
        )


def test_max_stops_respected():
    request = _request(
        _points(11),
        [
            Vehicle(id="vehicle-1", capacity_kg=100, max_stops=3),
            Vehicle(id="vehicle-2", capacity_kg=100, max_stops=2),
        ],
    )

    response = optimize_routes(request)

    limits = {vehicle.id: vehicle.max_stops for vehicle in request.vehicles}
    assert all(len(route.steps) <= limits[route.vehicle_id] for route in response.routes)
    assert len(response.unassigned_points) >= 6


def test_all_points_assigned_when_feasible():
    response = optimize_routes(generate_synthetic_request())

    assert response.unassigned_points == []
    assert response.partial is False
    assert response.message is None
    assert sum(len(route.steps) for route in response.routes) == 50
    assert 50 <= response.total_distance_km <= 150


def test_unassigned_when_infeasible():
    request = _request(
        _points(100, load_kg=100),
        [Vehicle(id="vehicle-1", capacity_kg=1000)],
    )

    response = optimize_routes(request)

    assert len(response.unassigned_points) > 0
    assert response.partial is True
    assert response.message is not None
    assert response.message.startswith("Infeasible:")
    assert "available vehicle capacity" in response.message
    assert "search budget" not in response.message


def test_infeasible_message_mentions_capacity():
    request = _request(
        _points(10, load_kg=100),
        [Vehicle(id="vehicle-1", capacity_kg=500)],
    )

    response = optimize_routes(request)

    assert response.partial is True
    assert len(response.unassigned_points) == 10
    assert response.message is not None
    assert response.message.startswith("Infeasible:")
    assert "total demand 1000 kg" in response.message
    assert "vehicle capacity 500 kg" in response.message
    assert "budget" not in response.message.lower()


def test_large_infeasible_request_fails_fast_with_structural_reason(monkeypatch):
    import backend.agents.routing.service as routing_service

    request = generate_synthetic_request(n_points=500, n_vehicles=3)

    def fail_if_solver_setup_is_reached(*args, **kwargs):
        raise AssertionError("Infeasible request should fail before building the matrix")

    monkeypatch.setattr(
        routing_service,
        "build_distance_matrix",
        fail_if_solver_setup_is_reached,
    )
    response = optimize_routes(request)

    assert response.routes == []
    assert response.unassigned_points == [point.id for point in request.points]
    assert response.partial is True
    assert response.solve_time_ms == 0
    assert response.message is not None
    assert response.message.startswith("Infeasible:")
    assert "total demand" in response.message
    assert "available vehicle capacity" in response.message
    assert "exceed the combined vehicle stop limit" in response.message
    assert "search budget" not in response.message


def test_determinism_same_seed():
    request = generate_synthetic_request(n_points=8, n_vehicles=2, seed=42)

    first = optimize_routes(request)
    second = optimize_routes(request)

    first_routes = [
        (route.vehicle_id, [step.point_id for step in route.steps], route.total_distance_km)
        for route in first.routes
    ]
    second_routes = [
        (route.vehicle_id, [step.point_id for step in route.steps], route.total_distance_km)
        for route in second.routes
    ]
    assert first_routes == second_routes


def test_timeout_returns_partial_with_budget_message():
    request = generate_synthetic_request(
        n_points=200,
        n_vehicles=5,
        capacity_kg_per_vehicle=10_000,
    )
    request = request.model_copy(
        update={
            "vehicles": [
                vehicle.model_copy(update={"max_stops": 50})
                for vehicle in request.vehicles
            ]
        }
    )
    assert sum(point.expected_kg for point in request.points) < sum(
        vehicle.capacity_kg for vehicle in request.vehicles
    )
    assert len(request.points) <= sum(vehicle.max_stops for vehicle in request.vehicles)

    response = optimize_routes(request, _time_limit_ms=1)

    assert isinstance(response, RoutingResponse)
    assert response.partial is True
    assert response.message is not None
    assert "budget" in response.message.lower()


def test_timeout_module_limit_returns_budget_message(monkeypatch):
    import backend.agents.routing.service as routing_service

    monkeypatch.setattr(routing_service, "SOLVER_TIME_LIMIT_MS", 1)
    response = optimize_routes(generate_synthetic_request(n_points=30, n_vehicles=2))

    assert response.partial is True
    assert response.message is not None
    assert "budget" in response.message.lower()


def test_solver_success_with_unassigned_points_reports_vehicle_constraints():
    request = _request(
        _points(3, load_kg=6),
        [
            Vehicle(id="vehicle-1", capacity_kg=10),
            Vehicle(id="vehicle-2", capacity_kg=10),
        ],
    )

    response = optimize_routes(request)

    assert response.unassigned_points
    assert response.partial is True
    assert response.message is not None
    assert "unassigned due to vehicle capacity or stop constraints" in response.message
    assert "budget" not in response.message.lower()


def test_no_vehicles_returns_empty_routes_and_all_points_unassigned():
    request = _request(_points(5), [])

    response = optimize_routes(request)

    assert response.routes == []
    assert response.unassigned_points == [point.id for point in request.points]
    assert response.message == "No vehicles are available; all collection points are unassigned."


def test_synthetic_request_end_to_end():
    request = generate_synthetic_request()
    started_at = time.perf_counter()

    response = optimize_routes(request)

    elapsed_seconds = time.perf_counter() - started_at
    assert isinstance(response, RoutingResponse)
    assert response.data_source == "synthetic"
    assert response.unassigned_points == []
    assert response.total_distance_km == pytest.approx(
        sum(route.total_distance_km for route in response.routes)
    )
    assert elapsed_seconds < 5
