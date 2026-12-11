import pytest

from backend.agents.routing.distances import (
    build_distance_matrix,
    haversine_distance_km,
)
from backend.agents.routing.schemas import CollectionPoint, Depot


def test_haversine_known_cities():
    distance_km = haversine_distance_km(48.8566, 2.3522, 51.5072, -0.1276)

    assert distance_km == pytest.approx(343, rel=0.01)


def test_distance_matrix_symmetric_with_zero_diagonal():
    depot = Depot(id="depot", name="Test depot", lat=33.57, lon=-7.60)
    points = [
        CollectionPoint(
            id=f"point-{index}",
            name=f"Test point {index}",
            lat=33.55 + index * 0.01,
            lon=-7.62 + index * 0.01,
            expected_kg=10,
        )
        for index in range(3)
    ]

    matrix = build_distance_matrix(points, depot)

    assert len(matrix) == 4
    assert all(len(row) == 4 for row in matrix)
    assert all(matrix[index][index] == 0 for index in range(4))
    assert matrix == [list(row) for row in zip(*matrix, strict=True)]
    assert all(isinstance(value, int) for row in matrix for value in row)
