"""Geographic distance helpers for explicitly synthetic routing costs."""

from __future__ import annotations

import math

from backend.agents.routing.schemas import CollectionPoint, Depot

EARTH_MEAN_RADIUS_KM = 6371.0088


def haversine_distance_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Return great-circle distance in kilometres using the haversine formula.

    This is a straight-line spherical approximation, not a road distance. It
    cannot represent street layout, traffic, access restrictions, or road
    detours, and must not be presented as an observed urban travel distance.
    """
    latitude1 = math.radians(lat1)
    latitude2 = math.radians(lat2)
    latitude_delta = latitude2 - latitude1
    longitude_delta = math.radians(lon2 - lon1)
    haversine = (
        math.sin(latitude_delta / 2) ** 2
        + math.cos(latitude1)
        * math.cos(latitude2)
        * math.sin(longitude_delta / 2) ** 2
    )
    central_angle = 2 * math.asin(math.sqrt(min(1.0, haversine)))
    return EARTH_MEAN_RADIUS_KM * central_angle


def build_distance_matrix(
    points: list[CollectionPoint],
    depot: Depot,
) -> list[list[int]]:
    """Build a symmetric ``(N+1) × (N+1)`` matrix of integer metres.

    Index zero is the depot and indices one through N correspond to ``points``
    in input order. Distances are rounded haversine great-circle estimates;
    they are not road-network distances and can materially underestimate
    urban travel. Use an attributed road-routing source for real-world costs.
    """
    coordinates = [(depot.lat, depot.lon)] + [
        (point.lat, point.lon) for point in points
    ]
    matrix = [[0] * len(coordinates) for _ in coordinates]
    for row in range(len(coordinates)):
        for column in range(row + 1, len(coordinates)):
            distance_m = round(
                haversine_distance_km(*coordinates[row], *coordinates[column]) * 1000
            )
            matrix[row][column] = distance_m
            matrix[column][row] = distance_m
    return matrix
