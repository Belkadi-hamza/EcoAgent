"""Timeout-bounded HTTP adapters for the four versioned domain-agent APIs."""

from __future__ import annotations

import asyncio
import logging
import os
import time
from typing import Any

import httpx

from backend.agents.circularity.schemas import CircularityInput
from backend.agents.routing.schemas import RoutingRequest

logger = logging.getLogger(__name__)
API_BASE_URL = os.getenv("ECOAGENT_API_BASE_URL", "http://127.0.0.1:8000").rstrip("/")

TOOL_TIMEOUTS: dict[str, float] = {
    "forecast": 10.0,
    "routing": 30.0,
    "classification": 5.0,
    "circularity": 5.0,
}


class ToolError(RuntimeError):
    """A domain-agent HTTP call failed, timed out, or returned an invalid response."""

    def __init__(
        self,
        tool_name: str,
        message: str,
        *,
        status_code: int | None = None,
    ) -> None:
        super().__init__(message)
        self.tool_name = tool_name
        self.status_code = status_code


def _safe_log_arguments(arguments: dict[str, Any]) -> dict[str, Any]:
    """Avoid logging image contents while preserving useful call diagnostics."""
    safe = dict(arguments)
    if "image_base64" in safe:
        encoded = str(safe["image_base64"])
        safe["image_base64"] = f"<redacted:{len(encoded)} chars>"
    return safe


async def _post_json(
    tool_name: str,
    path: str,
    payload: dict[str, Any],
    *,
    timeout: float,
    client: httpx.AsyncClient | None = None,
) -> dict[str, Any]:
    """POST JSON with per-call timeout and one retry for connection-level errors."""
    url = f"{API_BASE_URL}{path}"
    started = time.perf_counter()
    status_code: int | None = None
    last_network_error: Exception | None = None

    for attempt in range(2):
        owns_client = client is None
        active_client = client or httpx.AsyncClient(timeout=timeout)
        try:
            response = await active_client.post(url, json=payload, timeout=timeout)
            status_code = response.status_code
            if 400 <= status_code < 500:
                raise ToolError(
                    tool_name,
                    f"{tool_name} rejected the request with HTTP {status_code}.",
                    status_code=status_code,
                )
            if status_code >= 500:
                raise ToolError(
                    tool_name,
                    f"{tool_name} returned HTTP {status_code}.",
                    status_code=status_code,
                )
            try:
                result = response.json()
            except ValueError as exc:
                raise ToolError(
                    tool_name,
                    f"{tool_name} returned a non-JSON response.",
                    status_code=status_code,
                ) from exc
            if not isinstance(result, dict):
                raise ToolError(
                    tool_name,
                    f"{tool_name} returned a JSON value other than an object.",
                    status_code=status_code,
                )
            logger.info(
                "orchestration_tool_completed",
                extra={
                    "tool_name": tool_name,
                    "args": _safe_log_arguments(payload),
                    "latency_ms": round((time.perf_counter() - started) * 1000, 3),
                    "status": status_code,
                },
            )
            return result
        except ToolError:
            raise
        except httpx.TimeoutException as exc:
            last_network_error = exc
            if attempt == 1:
                raise ToolError(
                    tool_name,
                    f"{tool_name} timed out after {timeout:g}s.",
                ) from exc
        except httpx.NetworkError as exc:
            last_network_error = exc
            if attempt == 1:
                raise ToolError(
                    tool_name,
                    f"{tool_name} network request failed after one retry.",
                ) from exc
        except httpx.HTTPError as exc:
            raise ToolError(tool_name, f"{tool_name} HTTP request failed.") from exc
        finally:
            if owns_client:
                await active_client.aclose()

    raise ToolError(tool_name, f"{tool_name} network request failed.") from last_network_error


async def forecast_waste(
    area_id: str,
    waste_type: str,
    horizon: int,
    *,
    client: httpx.AsyncClient | None = None,
) -> dict[str, Any]:
    """Request a monthly forecast from the versioned forecasting API."""
    return await _post_json(
        "forecast",
        "/v1/forecast",
        {"area_id": area_id, "waste_type": waste_type, "horizon": horizon},
        timeout=TOOL_TIMEOUTS["forecast"],
        client=client,
    )


async def optimize_routes(
    request: RoutingRequest,
    *,
    client: httpx.AsyncClient | None = None,
) -> dict[str, Any]:
    """Request route optimization using the validated routing request schema."""
    return await _post_json(
        "routing",
        "/v1/routing/optimize",
        request.model_dump(mode="json"),
        timeout=TOOL_TIMEOUTS["routing"],
        client=client,
    )


async def classify_image(
    image_base64: str,
    *,
    client: httpx.AsyncClient | None = None,
) -> dict[str, Any]:
    """Request image classification without logging or retaining image content."""
    return await _post_json(
        "classification",
        "/v1/classification/classify",
        {"image_base64": image_base64},
        timeout=TOOL_TIMEOUTS["classification"],
        client=client,
    )


async def compute_circularity(
    period: str,
    flows_kg: dict[str, float],
    *,
    client: httpx.AsyncClient | None = None,
) -> dict[str, Any]:
    """Request transparent circularity metrics for caller-supplied flow masses."""
    payload = CircularityInput(period=period, flows_kg=flows_kg)
    return await _post_json(
        "circularity",
        "/v1/circularity/evaluate",
        payload.model_dump(mode="json"),
        timeout=TOOL_TIMEOUTS["circularity"],
        client=client,
    )


async def check_agent_health(
    *,
    client: httpx.AsyncClient | None = None,
) -> list[dict[str, str]]:
    """Check all four agent health routes with bounded concurrent HTTP calls."""
    paths = {
        "forecast": "/v1/forecast/health",
        "routing": "/v1/routing/health",
        "classification": "/v1/classification/health",
        "circularity": "/v1/circularity/health",
    }

    async def check(name: str, path: str) -> dict[str, str]:
        owns_client = client is None
        active_client = client or httpx.AsyncClient(timeout=2.0)
        try:
            response = await active_client.get(f"{API_BASE_URL}{path}", timeout=2.0)
            body = response.json() if response.headers.get("content-type", "").startswith("application/json") else {}
            reported_status = body.get("status") if isinstance(body, dict) else None
            status = str(reported_status or ("ready" if response.is_success else "unavailable"))
            return {
                "name": name,
                "status": status if response.is_success else "unavailable",
            }
        except (httpx.HTTPError, ValueError):
            return {"name": name, "status": "unavailable"}
        finally:
            if owns_client:
                await active_client.aclose()

    return await asyncio.gather(
        *(check(name, path) for name, path in paths.items())
    )
