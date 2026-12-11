import json

import pytest
from pydantic import ValidationError

from backend.agents.routing import (
    CollectionPoint,
    Depot,
    RouteResult,
    RouteStep,
    RoutingRequest,
    RoutingResponse,
    Vehicle,
    optimize_routes,
)
from backend.agents.routing.schemas import CASABLANCA_SYNTHETIC_BBOX


def _point(point_id: str, expected_kg: float = 10.0) -> dict:
    return {
        "id": point_id,
        "name": f"Synthetic point {point_id}",
        "lat": 33.56,
        "lon": -7.61,
        "expected_kg": expected_kg,
    }


def _depot() -> dict:
    return {
        "id": "test-depot",
        "name": "Synthetic test depot",
        "lat": 33.57,
        "lon": -7.60,
    }


def test_routing_request_nominal_five_points_two_vehicles():
    request = RoutingRequest.model_validate({
        "depot": _depot(),
        "points": [_point(f"point-{index}") for index in range(5)],
        "vehicles": [
            {"id": "vehicle-1", "capacity_kg": 30},
            {"id": "vehicle-2", "capacity_kg": 30},
        ],
        "data_source": "synthetic",
    })

    assert len(request.points) == 5
    assert len(request.vehicles) == 2
    assert request.objective == "distance"
    assert request.points[0].priority == "normal"


def test_routing_request_accepts_insufficient_capacity_for_solver():
    request = RoutingRequest.model_validate({
        "depot": _depot(),
        "points": [_point("point-1", expected_kg=30)],
        "vehicles": [{"id": "vehicle-1", "capacity_kg": 20}],
        "data_source": "synthetic",
    })

    assert request.points[0].expected_kg > request.vehicles[0].capacity_kg


def test_coordinate_out_of_range_is_rejected():
    with pytest.raises(ValidationError, match="less than or equal to 90"):
        CollectionPoint(
            id="point-1",
            name="Invalid test point",
            lat=200,
            lon=-7.6,
            expected_kg=1,
        )


def test_data_source_is_required():
    request_data = {
        "depot": _depot(),
        "points": [_point("point-1")],
        "vehicles": [{"id": "vehicle-1", "capacity_kg": 20}],
    }
    with pytest.raises(ValidationError, match="data_source"):
        RoutingRequest.model_validate(request_data)


def test_synthetic_coordinates_outside_declared_bounding_box_are_rejected():
    outside_lat = CASABLANCA_SYNTHETIC_BBOX["north"] + 0.01
    request_data = {
        "depot": _depot(),
        "points": [_point("point-1")],
        "vehicles": [{"id": "vehicle-1", "capacity_kg": 20}],
        "data_source": "synthetic",
    }
    request_data["points"][0]["lat"] = outside_lat

    with pytest.raises(ValidationError, match="inside the declared Casablanca synthetic bounding box"):
        RoutingRequest.model_validate(request_data)


def test_routing_response_serializes_with_schema_version():
    response = RoutingResponse(
        routes=[
            RouteResult(
                vehicle_id="vehicle-1",
                steps=[
                    RouteStep(
                        point_id="point-1",
                        arrival_offset_min=12.5,
                        load_kg_after=10,
                        sequence=1,
                    )
                ],
                total_distance_km=2.5,
                total_duration_min=12.5,
                total_load_kg=10,
                unassigned_points=[],
                is_synthetic=True,
                data_source="synthetic",
            )
        ],
        total_distance_km=2.5,
        total_duration_min=12.5,
        algorithm="not-yet-solved",
        solve_time_ms=0,
        data_source="synthetic",
    )

    serialized = json.loads(response.model_dump_json())
    assert serialized["schema_version"] == "1.1"
    assert serialized["routes"][0]["schema_version"] == "1.1"
    assert serialized["routes"][0]["steps"][0]["arrival_offset_min"] == 12.5


def test_optimize_routes_returns_a_valid_response():
    request = RoutingRequest.model_validate({
        "depot": _depot(),
        "points": [_point("point-1")],
        "vehicles": [{"id": "vehicle-1", "capacity_kg": 20}],
        "data_source": "synthetic",
    })

    response = optimize_routes(request)

    assert isinstance(response, RoutingResponse)
    assert response.data_source == "synthetic"
    assert response.unassigned_points == []


def test_unavailable_vehicle_is_preserved_for_solver():
    request = RoutingRequest.model_validate({
        "depot": _depot(),
        "points": [_point("point-1", expected_kg=1)],
        "vehicles": [{"id": "vehicle-1", "capacity_kg": 20, "available": False}],
        "data_source": "synthetic",
    })

    assert request.vehicles[0].available is False


def test_no_vehicles_is_valid_for_solver():
    request = RoutingRequest.model_validate({
        "depot": _depot(),
        "points": [_point("point-1")],
        "vehicles": [],
        "data_source": "synthetic",
    })

    assert request.vehicles == []
