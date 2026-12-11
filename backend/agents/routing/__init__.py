"""Agent 2: vehicle routing optimization contracts and service entry point."""

from backend.agents.routing.schemas import (
    CollectionPoint,
    Depot,
    RouteResult,
    RouteStep,
    RoutingRequest,
    RoutingResponse,
    RoutingResult,
    Vehicle,
)
from backend.agents.routing.service import optimize_routes
from backend.agents.routing.synthetic import generate_synthetic_request

__all__ = [
    "optimize_routes",
    "RoutingRequest",
    "RoutingResult",
    "CollectionPoint",
    "Depot",
    "Vehicle",
    "RouteResult",
    "RouteStep",
    "RoutingResponse",
    "generate_synthetic_request",
]
