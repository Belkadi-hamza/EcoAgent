"""Routing service boundary; solver implementation is intentionally deferred."""

import logging

from backend.agents.routing.schemas import RoutingRequest, RoutingResponse

logger = logging.getLogger(__name__)


def optimize_routes(request: RoutingRequest) -> RoutingResponse:
    """Optimize collection routes for a capacitated vehicle routing problem.

    Planned solver: OR-Tools ``RoutingModel`` for a CVRP, initialized with
    ``FirstSolutionStrategy.PATH_CHEAPEST_ARC``. Demand will be measured in
    kilograms, and vehicle capacity and maximum stops will be enforced as
    routing dimensions/constraints.

    The travel-cost matrix must come from the request's declared ``data_source``:
    OSRM or OpenRouteService road-network costs when configured, or explicitly
    synthetic matrix values only for synthetic demo inputs. No distances or
    travel times may be invented from coordinates.

    The planned solver timeout is 30 seconds by default. Points that cannot be
    assigned under available vehicle capacity or stop limits will be reported
    as unassigned; they must never be silently discarded.

    Args:
        request: Validated routing request with explicit coordinate/cost provenance.

    Raises:
        NotImplementedError: Until the selected geographic data source and CVRP
            solver are implemented.
    """
    raise NotImplementedError("Routing solver not yet implemented — see docs/ROUTING_DESIGN.md")
