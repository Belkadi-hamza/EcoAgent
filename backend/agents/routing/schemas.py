"""Typed request and response contracts for the routing agent."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from backend.agents.routing.geo import CASABLANCA_BBOX

CASABLANCA_SYNTHETIC_BBOX = dict(
    zip(("south", "west", "north", "east"), CASABLANCA_BBOX, strict=True)
)


class CollectionPoint(BaseModel):
    """Collection location and expected waste mass; coordinates are WGS84 degrees and mass is kg."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1)
    name: str = Field(min_length=1)
    lat: float = Field(ge=-90, le=90, description="Latitude in WGS84 degrees.")
    lon: float = Field(ge=-180, le=180, description="Longitude in WGS84 degrees.")
    expected_kg: float = Field(ge=0, description="Expected collected waste mass in kilograms.")
    priority: Literal["low", "normal", "high"] = "normal"


class Depot(BaseModel):
    """Vehicle start/end location; coordinates are WGS84 latitude/longitude degrees."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1)
    name: str = Field(min_length=1)
    lat: float = Field(ge=-90, le=90, description="Latitude in WGS84 degrees.")
    lon: float = Field(ge=-180, le=180, description="Longitude in WGS84 degrees.")


class Vehicle(BaseModel):
    """Routing vehicle constraints; capacity is kilograms and max_stops counts collection points."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1)
    capacity_kg: float = Field(gt=0, description="Maximum payload capacity in kilograms.")
    max_stops: int = Field(default=20, ge=1, description="Maximum number of collection points.")
    available: bool = True


class RoutingRequest(BaseModel):
    """Optimization input; coordinates use WGS84, expected loads and capacities use kilograms."""

    model_config = ConfigDict(extra="forbid")

    depot: Depot
    points: list[CollectionPoint] = Field(min_length=1)
    vehicles: list[Vehicle] = Field(
        description="Vehicles available to the solver; an empty list leaves every point unassigned."
    )
    objective: Literal["distance", "time", "cost"] = "distance"
    data_source: Literal["osrm", "openrouteservice", "synthetic"]
    is_synthetic: bool = False

    @model_validator(mode="after")
    def validate_synthetic_bounds(self) -> "RoutingRequest":
        expected_synthetic = self.data_source == "synthetic"
        object.__setattr__(self, "is_synthetic", expected_synthetic)

        if self.data_source == "synthetic":
            locations = [("depot", self.depot.lat, self.depot.lon)]
            locations.extend(
                (f"collection point {point.id!r}", point.lat, point.lon)
                for point in self.points
            )
            for label, latitude, longitude in locations:
                if not (
                    CASABLANCA_BBOX[0] <= latitude <= CASABLANCA_BBOX[2]
                    and CASABLANCA_BBOX[1] <= longitude <= CASABLANCA_BBOX[3]
                ):
                    raise ValueError(
                        f"Synthetic {label} coordinates must be inside the declared "
                        "Casablanca synthetic bounding box."
                    )
        return self


class RouteStep(BaseModel):
    """One collection stop; arrival offset is minutes from route start and load is kilograms."""

    point_id: str
    arrival_offset_min: float | None = Field(
        default=None,
        ge=0,
        description="Minutes elapsed from route departure; null when not estimated.",
    )
    load_kg_after: float = Field(ge=0, description="Vehicle load after this stop, in kilograms.")
    sequence: int = Field(ge=1, description="One-based stop order.")


class RouteResult(BaseModel):
    """Vehicle route totals; distance is kilometres, duration is minutes, and load is kilograms."""

    vehicle_id: str
    steps: list[RouteStep]
    total_distance_km: float = Field(ge=0, description="Route distance in kilometres.")
    total_duration_min: float = Field(ge=0, description="Route duration in minutes.")
    total_load_kg: float = Field(ge=0, description="Collected waste mass in kilograms.")
    unassigned_points: list[str]
    is_synthetic: bool
    data_source: str
    schema_version: str = "1.1"


class RoutingResponse(BaseModel):
    """Optimization totals; distance is kilometres, duration is minutes, solve time is milliseconds."""

    routes: list[RouteResult]
    total_distance_km: float = Field(ge=0, description="Combined route distance in kilometres.")
    total_duration_min: float = Field(ge=0, description="Combined route duration in minutes.")
    algorithm: str
    solve_time_ms: float = Field(ge=0, description="Solver wall-clock time in milliseconds.")
    data_source: str
    unassigned_points: list[str] = Field(
        default_factory=list,
        description="Collection point IDs omitted because no feasible assignment was found.",
    )
    partial: bool = Field(
        default=False,
        description="Whether a feasible assignment could not cover every requested collection point.",
    )
    message: str | None = Field(
        default=None,
        description="Optional explanation for unavailable vehicles, unassigned points, or timeout.",
    )
    schema_version: str = "1.1"


RoutingResult = RoutingResponse
