from datetime import date, datetime
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, Field


class DataProvenance(StrEnum):
    PUBLIC = "public"
    SYNTHETIC = "synthetic"
    FIELD = "field_collected"


class AgentStatus(StrEnum):
    SUCCESS = "success"
    NEEDS_INPUT = "needs_input"
    LOW_CONFIDENCE = "low_confidence"
    ERROR = "error"


class AgentMetadata(BaseModel):
    agent_name: str
    status: AgentStatus
    generated_at: datetime
    provenance: DataProvenance
    notes: list[str] = Field(default_factory=list)


class WasteForecastInput(BaseModel):
    area_id: str = Field(min_length=1, json_schema_extra={"example": "Bronx_1"})
    waste_type: Literal["refuse", "paper", "mgp", "organics"] = Field(
        json_schema_extra={"example": "refuse"}
    )
    horizon: int = Field(default=3, ge=1, le=24, json_schema_extra={"example": 3})


class ForecastPrediction(BaseModel):
    month: date
    predicted_kg: float = Field(ge=0)


class ForecastEvaluation(BaseModel):
    n_train: int = Field(ge=0)
    n_test: int = Field(ge=0)
    mae_kg: float = Field(ge=0)
    wape: float | None = Field(default=None, ge=0)


class ForecastModelMetrics(BaseModel):
    mae_kg: float = Field(ge=0)
    wape: float | None = Field(default=None, ge=0)
    predictions: list[float]


class ForecastModelComparison(BaseModel):
    n_train: int = Field(ge=0)
    n_test: int = Field(ge=0)
    holdout_start: date
    holdout_end: date
    models: dict[str, ForecastModelMetrics]
    selected_model: Literal["seasonal_naive", "random_forest", "xgboost"]


class ModelComparisonResult(BaseModel):
    borough: str
    category: Literal["refuse", "paper", "mgp", "organics"]
    model: Literal["seasonal_naive", "random_forest", "xgboost"]
    mae_kg: float = Field(ge=0)
    rmse_kg: float = Field(ge=0)
    wape: float | None = Field(default=None, ge=0)
    n_folds: int = Field(ge=1)
    n_predictions: int = Field(ge=1)
    seed: int = Field(default=42, ge=0)
    partial_aggregate_months: int = Field(default=0, ge=0)
    selected_model: Literal["seasonal_naive", "random_forest", "xgboost"]
    is_best_model: bool


class WasteForecastOutput(BaseModel):
    agent: Literal["forecasting_generation"]
    area_id: str
    waste_type: Literal["refuse", "paper", "mgp", "organics"]
    unit: Literal["kg"]
    frequency: Literal["monthly"]
    horizon_months: int = Field(ge=1, le=24)
    predictions: list[ForecastPrediction]
    evaluation: ForecastEvaluation
    model_comparison: ForecastModelComparison
    selected_model: Literal["seasonal_naive", "random_forest", "xgboost"]
    model: Literal["seasonal_naive", "random_forest", "xgboost"]
    model_used: Literal["seasonal_naive", "random_forest", "xgboost"]
    provenance: Literal["public_nyc_dsny"]
    limitations: list[str]
    data_quality: Literal["ok", "interpolated", "fallback"] = "ok"
    n_missing_months: int = Field(default=0, ge=0)
    schema_version: str = "1.0"
    forecast_level: Literal["district", "borough", "city"] = "district"
    forecast_area_id: str | None = None
    is_partial_aggregate: bool = False


class RouteOptimizationInput(BaseModel):
    depot_id: str
    vehicle_capacities_kg: list[float] = Field(min_length=1)
    collection_points: list[dict]
    objective: Literal["distance", "time", "balanced"] = "balanced"


class RouteOptimizationOutput(BaseModel):
    status: AgentStatus
    total_distance_km: float | None = Field(default=None, ge=0)
    assigned_routes: list[dict] = Field(default_factory=list)
    unassigned_points: list[str] = Field(default_factory=list)
    metadata: AgentMetadata


class WasteClassificationInput(BaseModel):
    image_reference: str


class WasteClassificationOutput(BaseModel):
    predicted_class: str | None = None
    confidence: float = Field(ge=0, le=1)
    requires_human_review: bool
    metadata: AgentMetadata


class CircularityEvaluationInput(BaseModel):
    period_start: date
    period_end: date
    area_id: str
    collected_mass_kg: float = Field(ge=0)
    recycled_mass_kg: float = Field(ge=0)
    recovered_mass_kg: float = Field(ge=0)
    landfilled_mass_kg: float = Field(ge=0)


class CircularityEvaluationOutput(BaseModel):
    recycling_rate: float | None = Field(default=None, ge=0, le=1)
    recovery_rate: float | None = Field(default=None, ge=0, le=1)
    landfill_rate: float | None = Field(default=None, ge=0, le=1)
    consistency_warnings: list[str] = Field(default_factory=list)
    metadata: AgentMetadata
