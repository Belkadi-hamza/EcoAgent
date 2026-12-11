"""CVRP routing service using OR-Tools and explicitly synthetic distances."""

from __future__ import annotations

import logging
import math
import time

from backend.agents.routing.distances import build_distance_matrix
from backend.agents.routing.schemas import (
    RouteResult,
    RouteStep,
    RoutingRequest,
    RoutingResponse,
)

logger = logging.getLogger(__name__)

SOLVER_TIME_LIMIT_MS = 30_000
EARLY_STOP_TIME_LIMIT_MS = 4_000
SOLVER_SEED = 42
ESTIMATED_URBAN_SPEED_KMH = 30.0
KG_SCALE = 1000


def get_solver_version() -> str:
    """Import OR-Tools and return its installed version, or raise an actionable error."""
    try:
        import ortools
        from ortools.constraint_solver import pywrapcp
    except ImportError as exc:
        raise ImportError(
            "OR-Tools is required for route optimization. Install it with "
            "`pip install -r requirements.txt` (Python 3.11 project environment)."
        ) from exc
    if not hasattr(pywrapcp, "RoutingModel"):
        raise ImportError("The installed OR-Tools package does not provide RoutingModel.")
    return str(ortools.__version__)


def optimize_routes(
    request: RoutingRequest,
    *,
    _time_limit_ms: int | None = None,
) -> RoutingResponse:
    """Solve a synthetic Capacitated Vehicle Routing Problem (CVRP).

    OR-Tools ``RoutingModel`` starts with ``PATH_CHEAPEST_ARC`` and improves
    with ``GUIDED_LOCAL_SEARCH``. Arc costs are rounded integer metres from a
    haversine matrix; these are straight-line estimates, not road distances.
    The capacity dimension uses integer grams to preserve fractional kilogram
    demands, while a second dimension limits stops per vehicle.

    The default search limit is 30 seconds. Solver disjunctions allow points
    beyond aggregate capacity or stop limits to remain explicitly unassigned;
    high-priority points receive larger drop penalties. Routes and durations
    are estimated using a constant 30 km/h urban speed. The fixed seed is 42;
    the routing solver is configured for deterministic single-threaded search.

    OR-Tools is imported lazily so importing the routing package does not
    require the optional solver. If it is unavailable when solving is
    requested, an actionable ``ImportError`` is raised.

    Args:
        request: Validated routing request with synthetic coordinates and loads.

    Raises:
        ImportError: If OR-Tools is not installed.
        ValueError: If the request asks for unavailable geographic costs or an
            objective that cannot be represented by the configured model, or
            if the private solver time-limit override is not positive.
    """
    if _time_limit_ms is not None and _time_limit_ms < 1:
        raise ValueError("_time_limit_ms must be a positive integer.")

    if request.data_source != "synthetic":
        raise ValueError(
            "The v1 solver currently supports only data_source='synthetic'; "
            "OSRM and OpenRouteService costs are not configured."
        )
    if request.objective == "cost":
        raise ValueError(
            "The 'cost' objective is unavailable until vehicle operating costs are defined."
        )

    available_vehicles = [vehicle for vehicle in request.vehicles if vehicle.available]
    all_point_ids = [point.id for point in request.points]
    if not available_vehicles:
        result = RoutingResponse(
            routes=[],
            total_distance_km=0.0,
            total_duration_min=0.0,
            algorithm="OR-Tools RoutingModel (no available vehicles)",
            solve_time_ms=0.0,
            data_source=request.data_source,
            unassigned_points=all_point_ids,
            partial=True,
            message="No vehicles are available; all collection points are unassigned.",
        )
        logger.info(
            "routing_optimization_completed",
            extra={
                "solve_time_ms": 0.0,
                "n_routes": 0,
                "n_unassigned": len(all_point_ids),
                "objective_value": None,
            },
        )
        return result

    total_demand_kg = sum(point.expected_kg for point in request.points)
    total_capacity_kg = sum(vehicle.capacity_kg for vehicle in available_vehicles)
    total_max_stops = sum(vehicle.max_stops for vehicle in available_vehicles)
    infeasibility_reasons: list[str] = []
    if total_demand_kg > total_capacity_kg:
        infeasibility_reasons.append(
            f"total demand {total_demand_kg:.0f} kg exceeds available "
            f"vehicle capacity {total_capacity_kg:.0f} kg"
        )
    if len(request.points) > total_max_stops:
        infeasibility_reasons.append(
            f"{len(request.points)} points exceed the combined vehicle stop limit "
            f"of {total_max_stops}"
        )
    oversized_point_ids = [
        point.id
        for point in request.points
        if all(point.expected_kg > vehicle.capacity_kg for vehicle in available_vehicles)
    ]
    if oversized_point_ids:
        infeasibility_reasons.append(
            f"{len(oversized_point_ids)} point(s) individually exceed every available "
            "vehicle's capacity"
        )

    if infeasibility_reasons:
        message = "Infeasible: " + "; ".join(infeasibility_reasons) + "."
        result = RoutingResponse(
            routes=[],
            total_distance_km=0.0,
            total_duration_min=0.0,
            algorithm="OR-Tools RoutingModel (infeasibility pre-check)",
            solve_time_ms=0.0,
            data_source=request.data_source,
            unassigned_points=all_point_ids,
            partial=True,
            message=message,
        )
        logger.info(
            "routing_optimization_infeasible",
            extra={
                "solve_time_ms": 0.0,
                "n_routes": 0,
                "n_unassigned": len(all_point_ids),
                "total_demand_kg": total_demand_kg,
                "total_capacity_kg": total_capacity_kg,
                "total_max_stops": total_max_stops,
                "objective_value": None,
            },
        )
        return result

    if request.objective not in {"distance", "time"}:
        raise ValueError(f"Unsupported routing objective: {request.objective!r}.")

    try:
        from ortools.constraint_solver import pywrapcp, routing_enums_pb2
    except ImportError as exc:
        raise ImportError(
            "OR-Tools is required for route optimization. Install it with "
            "`pip install -r requirements.txt` (Python 3.11 project environment)."
        ) from exc

    matrix = build_distance_matrix(request.points, request.depot)
    manager = pywrapcp.RoutingIndexManager(
        len(request.points) + 1,
        len(available_vehicles),
        0,
    )
    routing = pywrapcp.RoutingModel(manager)

    def distance_callback(from_index: int, to_index: int) -> int:
        from_node = manager.IndexToNode(from_index)
        to_node = manager.IndexToNode(to_index)
        return matrix[from_node][to_node]

    distance_callback_index = routing.RegisterTransitCallback(distance_callback)
    routing.SetArcCostEvaluatorOfAllVehicles(distance_callback_index)

    def demand_callback(from_index: int) -> int:
        node = manager.IndexToNode(from_index)
        if node == 0:
            return 0
        return math.ceil(request.points[node - 1].expected_kg * KG_SCALE - 1e-9)

    demand_callback_index = routing.RegisterUnaryTransitCallback(demand_callback)
    capacities_grams = [
        math.floor(vehicle.capacity_kg * KG_SCALE + 1e-9)
        for vehicle in available_vehicles
    ]
    routing.AddDimensionWithVehicleCapacity(
        demand_callback_index,
        0,
        capacities_grams,
        False,
        "Capacity",
    )
    capacity_dimension = routing.GetDimensionOrDie("Capacity")
    for vehicle_index in range(len(available_vehicles)):
        capacity_dimension.CumulVar(routing.Start(vehicle_index)).SetValue(0)

    def stop_callback(from_index: int, to_index: int) -> int:
        to_node = manager.IndexToNode(to_index)
        return int(to_node != 0)

    stop_callback_index = routing.RegisterTransitCallback(stop_callback)
    routing.AddDimension(
        stop_callback_index,
        0,
        max(vehicle.max_stops for vehicle in available_vehicles),
        True,
        "MaxStops",
    )
    stops_dimension = routing.GetDimensionOrDie("MaxStops")
    for vehicle_index, vehicle in enumerate(available_vehicles):
        stops_dimension.CumulVar(routing.End(vehicle_index)).SetMax(vehicle.max_stops)

    maximum_arc_m = max(max(row) for row in matrix)
    drop_penalty = max(1, (len(request.points) + 1) * maximum_arc_m + 1)
    priority_multiplier = {"low": 1, "normal": 2, "high": 3}
    for point_index, point in enumerate(request.points, start=1):
        routing.AddDisjunction(
            [manager.NodeToIndex(point_index)],
            drop_penalty * priority_multiplier[point.priority],
        )

    search_parameters = pywrapcp.DefaultRoutingSearchParameters()
    search_parameters.first_solution_strategy = (
        routing_enums_pb2.FirstSolutionStrategy.PATH_CHEAPEST_ARC
    )
    search_parameters.local_search_metaheuristic = (
        routing_enums_pb2.LocalSearchMetaheuristic.GUIDED_LOCAL_SEARCH
    )
    solver_time_limit_ms = _time_limit_ms or SOLVER_TIME_LIMIT_MS
    search_parameters.time_limit.FromMilliseconds(solver_time_limit_ms)
    search_parameters.sat_parameters.random_seed = SOLVER_SEED
    search_parameters.sat_parameters.num_search_workers = 1

    started_at = time.perf_counter()
    early_stop_ms = min(solver_time_limit_ms, EARLY_STOP_TIME_LIMIT_MS)

    def stop_after_latency_budget() -> None:
        if (time.perf_counter() - started_at) * 1000 >= early_stop_ms:
            routing.solver().FinishCurrentSearch()

    routing.AddAtSolutionCallback(stop_after_latency_budget)
    solution = routing.SolveWithParameters(search_parameters)
    solve_time_ms = (time.perf_counter() - started_at) * 1000
    solve_status = routing.status()
    status_enum = routing_enums_pb2.RoutingSearchStatus.Value
    if solution is None:
        if solve_status == status_enum.ROUTING_FAIL_TIMEOUT:
            message = "Solver search budget reached before a solution was found."
        elif solve_status == status_enum.ROUTING_FAIL:
            message = "Solver could not find a solution for the configured constraints."
        elif solve_status == status_enum.ROUTING_INFEASIBLE:
            message = "Routing constraints are infeasible for the requested points."
        else:
            message = f"Solver returned no solution (status={solve_status})."
        result = RoutingResponse(
            routes=[],
            total_distance_km=0.0,
            total_duration_min=0.0,
            algorithm="OR-Tools RoutingModel (PATH_CHEAPEST_ARC + GUIDED_LOCAL_SEARCH)",
            solve_time_ms=solve_time_ms,
            data_source=request.data_source,
            unassigned_points=all_point_ids,
            partial=True,
            message=message,
        )
        logger.info(
            "routing_optimization_completed",
            extra={
                "solve_time_ms": solve_time_ms,
                "n_routes": 0,
                "n_unassigned": len(all_point_ids),
                "solver_status": solve_status,
                "objective_value": None,
            },
        )
        return result

    routes: list[RouteResult] = []
    globally_assigned: set[str] = set()
    total_distance_m = 0
    for vehicle_index, vehicle in enumerate(available_vehicles):
        index = routing.Start(vehicle_index)
        previous_node = 0
        elapsed_distance_m = 0
        cumulative_load_kg = 0.0
        steps: list[RouteStep] = []
        route_distance_m = 0
        while not routing.IsEnd(index):
            next_index = solution.Value(routing.NextVar(index))
            node = manager.IndexToNode(next_index)
            route_distance_m += matrix[previous_node][node]
            elapsed_distance_m += matrix[previous_node][node]
            if node != 0:
                point = request.points[node - 1]
                cumulative_load_kg += point.expected_kg
                globally_assigned.add(point.id)
                steps.append(
                    RouteStep(
                        point_id=point.id,
                        arrival_offset_min=(
                            elapsed_distance_m
                            / 1000
                            / ESTIMATED_URBAN_SPEED_KMH
                            * 60
                        ),
                        load_kg_after=cumulative_load_kg,
                        sequence=len(steps) + 1,
                    )
                )
            previous_node = node
            index = next_index

        if steps:
            total_distance_m += route_distance_m
            distance_km = route_distance_m / 1000
            routes.append(
                RouteResult(
                    vehicle_id=vehicle.id,
                    steps=steps,
                    total_distance_km=distance_km,
                    total_duration_min=(
                        distance_km / ESTIMATED_URBAN_SPEED_KMH * 60
                    ),
                    total_load_kg=cumulative_load_kg,
                    unassigned_points=[],
                    is_synthetic=request.is_synthetic,
                    data_source=request.data_source,
                )
            )

    unassigned_points = [
        point.id for point in request.points if point.id not in globally_assigned
    ]
    partial = bool(unassigned_points)
    if solve_status == status_enum.ROUTING_FAIL_TIMEOUT:
        message = (
            "Search budget reached; best solution returned"
            + (
                f" with {len(unassigned_points)} point(s) unassigned."
                if unassigned_points
                else "."
            )
        )
    elif unassigned_points:
        message = (
            f"{len(unassigned_points)} point(s) unassigned due to vehicle "
            "capacity or stop constraints."
        )
    elif solve_status == status_enum.ROUTING_FAIL:
        message = "No feasible solution found."
    elif solve_status == status_enum.ROUTING_INFEASIBLE:
        message = "No feasible solution found: routing constraints are infeasible."
    else:
        message = None
    total_distance_km = total_distance_m / 1000
    result = RoutingResponse(
        routes=routes,
        total_distance_km=total_distance_km,
        total_duration_min=total_distance_km / ESTIMATED_URBAN_SPEED_KMH * 60,
        algorithm="OR-Tools RoutingModel (PATH_CHEAPEST_ARC + GUIDED_LOCAL_SEARCH)",
        solve_time_ms=solve_time_ms,
        data_source=request.data_source,
        unassigned_points=unassigned_points,
        partial=partial,
        message=message,
    )
    logger.info(
        "routing_optimization_completed",
        extra={
            "solve_time_ms": solve_time_ms,
            "n_routes": len(routes),
            "n_unassigned": len(unassigned_points),
            "solver_status": solve_status,
            "objective_value": solution.ObjectiveValue(),
        },
    )
    return result
