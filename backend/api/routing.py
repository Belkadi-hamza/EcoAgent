"""Versioned HTTP endpoints for the routing optimization service."""

from __future__ import annotations

import asyncio
import logging
import time
import uuid

from fastapi import APIRouter, HTTPException, Query, Request, status

from backend.agents.routing.schemas import RoutingRequest, RoutingResponse
from backend.agents.routing.service import get_solver_version, optimize_routes
from backend.agents.routing.synthetic import generate_synthetic_request

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/v1/routing", tags=["routing"])
ROUTING_TIMEOUT_SECONDS = 35
API_SCHEMA_VERSION = "1.1"


def _request_id(request: Request) -> str:
    return request.headers.get("x-request-id") or str(uuid.uuid4())


async def _optimize(
    payload: RoutingRequest,
    request_id: str,
) -> RoutingResponse:
    started_at = time.perf_counter()
    result: RoutingResponse | None = None
    try:
        result = await asyncio.wait_for(
            asyncio.to_thread(optimize_routes, payload),
            timeout=ROUTING_TIMEOUT_SECONDS,
        )
        return result.model_copy(
            update={
                "schema_version": API_SCHEMA_VERSION,
                "routes": [
                    route.model_copy(update={"schema_version": API_SCHEMA_VERSION})
                    for route in result.routes
                ],
            }
        )
    except asyncio.TimeoutError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Solver timeout, try with fewer points",
        ) from exc
    except ImportError as exc:
        logger.exception("routing_solver_unavailable", extra={"request_id": request_id})
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(exc),
        ) from exc
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("routing_optimization_failed", extra={"request_id": request_id})
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Routing optimization failed.",
        ) from exc
    finally:
        logger.info(
            "routing_v1_request_completed",
            extra={
                "request_id": request_id,
                "n_points": len(payload.points),
                "n_vehicles": len(payload.vehicles),
                "latency_ms": round((time.perf_counter() - started_at) * 1000, 3),
                "partial": result.partial if result else None,
                "n_unassigned": len(result.unassigned_points) if result else None,
            },
        )


@router.post("/optimize", response_model=RoutingResponse)
async def optimize_routing_v1(
    payload: RoutingRequest,
    request: Request,
) -> RoutingResponse:
    """Optimize a supplied routing request using the CVRP solver."""
    return await _optimize(payload, _request_id(request))


@router.get("/health")
async def routing_health() -> dict[str, str]:
    """Report whether the OR-Tools CVRP solver can be imported."""
    try:
        version = get_solver_version()
    except ImportError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
    return {
        "status": "ready",
        "ortools_version": version,
        "solver": "cvrp_guided_local_search",
    }


@router.post("/demo", response_model=RoutingResponse)
async def routing_demo(
    request: Request,
    n_points: int = Query(default=50, ge=1),
    n_vehicles: int = Query(default=3, ge=1),
) -> RoutingResponse:
    """Generate and solve a reproducible synthetic Casablanca demo request."""
    request_id = _request_id(request)
    try:
        payload = generate_synthetic_request(
            n_points=n_points,
            n_vehicles=n_vehicles,
            seed=42,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(exc),
        ) from exc
    return await _optimize(payload, request_id)
