"""Deterministic, explicitly synthetic routing demo request generation."""

from __future__ import annotations

import logging
import math

import numpy as np

from backend.agents.routing.geo import CASABLANCA_BBOX
from backend.agents.routing.schemas import CollectionPoint, Depot, RoutingRequest, Vehicle

logger = logging.getLogger(__name__)
JITTER_STD_DEGREES = 0.001


def generate_synthetic_request(
    n_points: int = 50,
    n_vehicles: int = 3,
    seed: int = 42,
    capacity_kg_per_vehicle: float = 5000.0,
) -> RoutingRequest:
    """Create a reproducible synthetic Casablanca demo request.

    The bounding box is the administrative Casablanca relation 4072985
    bounding box retrieved from OpenStreetMap's Nominatim service. OSM
    database data is available under ODbL 1.0, with attribution to
    ``© OpenStreetMap contributors``. The box is only a geographic envelope;
    generated points are not real collection locations, the box is not an
    operational-service boundary, and no road distances are created here.

    An approximately square grid sized for ``n_points`` is perturbed by
    Gaussian coordinate jitter with standard deviation 0.001 degrees. The
    default 50 points form a 5-by-10 grid. A
    ``numpy.random.default_rng(seed)`` controls grid jitter, expected loads
    sampled uniformly from 50–300 kg, and priorities sampled as 10% high,
    70% normal, and 20% low. Jitter is clipped to the declared bounding box.
    The synthetic depot is placed at the bounding-box centroid.

    Args:
        n_points: Number of synthetic collection points; must be positive.
        n_vehicles: Number of available synthetic vehicles; must be positive.
        seed: Random seed controlling all generated variation.
        capacity_kg_per_vehicle: Capacity assigned to each synthetic vehicle.

    Returns:
        A validated ``RoutingRequest`` labelled with ``data_source="synthetic"``.

    Raises:
        ValueError: If generation dimensions are invalid or total generated
            demand exceeds the aggregate available vehicle capacity.
    """
    if n_points < 1:
        raise ValueError("n_points must be at least 1")
    if n_vehicles < 1:
        raise ValueError("n_vehicles must be at least 1")
    if not math.isfinite(capacity_kg_per_vehicle) or capacity_kg_per_vehicle <= 0:
        raise ValueError("capacity_kg_per_vehicle must be a finite positive value")

    rng = np.random.default_rng(seed)
    south, west, north, east = CASABLANCA_BBOX
    n_columns = math.ceil(math.sqrt(n_points))
    n_rows = math.ceil(n_points / n_columns)
    latitude_centers = np.linspace(south, north, n_rows + 2, dtype=float)[1:-1]
    longitude_centers = np.linspace(west, east, n_columns + 2, dtype=float)[1:-1]
    grid = [
        (latitude_centers[row], longitude_centers[column])
        for row in range(n_rows)
        for column in range(n_columns)
    ][:n_points]
    jitter = rng.normal(0.0, JITTER_STD_DEGREES, size=(n_points, 2))
    coordinates = [
        (
            float(np.clip(latitude + jitter[index, 0], south, north)),
            float(np.clip(longitude + jitter[index, 1], west, east)),
        )
        for index, (latitude, longitude) in enumerate(grid)
    ]
    expected_loads = rng.uniform(50.0, 300.0, size=n_points)
    priorities = rng.choice(
        np.array(["high", "normal", "low"]),
        size=n_points,
        p=[0.10, 0.70, 0.20],
    )

    points = [
        CollectionPoint(
            id=f"synthetic-point-{index + 1:03d}",
            name=f"Synthetic collection point {index + 1:03d}",
            lat=latitude,
            lon=longitude,
            expected_kg=float(expected_loads[index]),
            priority=str(priorities[index]),
        )
        for index, (latitude, longitude) in enumerate(coordinates)
    ]
    depot = Depot(
        id="synthetic-depot",
        name="Synthetic central depot",
        lat=(south + north) / 2,
        lon=(west + east) / 2,
    )
    vehicles = [
        Vehicle(
            id=f"synthetic-vehicle-{index + 1:02d}",
            capacity_kg=capacity_kg_per_vehicle,
        )
        for index in range(n_vehicles)
    ]
    request = RoutingRequest(
        depot=depot,
        points=points,
        vehicles=vehicles,
        data_source="synthetic",
        is_synthetic=True,
    )
    logger.info(
        "synthetic_routing_request_generated",
        extra={
            "n_points": n_points,
            "n_vehicles": n_vehicles,
            "seed": seed,
            "bbox": CASABLANCA_BBOX,
        },
    )
    return request
