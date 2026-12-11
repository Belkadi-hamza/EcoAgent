from __future__ import annotations

import asyncio
import json
import logging
import pickle
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import APIRouter, HTTPException, Request, Response, status

from backend.agents.forecasting.service import (
    predict_waste,
    predict_with_pretrained_model,
    prepare_borough_forecast_data,
    resolve_borough,
)
from backend.schemas.agents import WasteForecastInput, WasteForecastOutput

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/agents", tags=["forecasting"])
v1_router = APIRouter(prefix="/v1/forecast", tags=["forecasting-v1"])
ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "data/processed/waste_monthly_long.csv"
MODEL_ROOT = ROOT / "models"
MODEL_MAX_AGE_DAYS = 90
INFERENCE_TIMEOUT_SECONDS = 10
MODEL_NAMES = {"seasonal_naive", "random_forest", "xgboost"}


def _model_status(metadata: dict[str, Any], now: datetime | None = None) -> str:
    trained_at = datetime.fromisoformat(str(metadata["trained_at"]).replace("Z", "+00:00"))
    if trained_at.tzinfo is None:
        trained_at = trained_at.replace(tzinfo=timezone.utc)
    current_time = now or datetime.now(timezone.utc)
    return "stale" if (current_time - trained_at).total_seconds() > MODEL_MAX_AGE_DAYS * 86400 else "ready"


def load_forecast_runtime(app: Any) -> None:
    """Load processed observations and persisted estimators once at application startup."""
    app.state.forecast_data = None
    app.state.forecast_borough_data = None
    app.state.forecast_models = {}
    if DATA_PATH.exists():
        app.state.forecast_data = pd.read_csv(DATA_PATH, parse_dates=["month"])
        app.state.forecast_borough_data = prepare_borough_forecast_data(app.state.forecast_data)
        logger.info("forecast_runtime_data_loaded", extra={"rows": len(app.state.forecast_data)})
    else:
        logger.error("forecast_runtime_data_missing", extra={"data_path": str(DATA_PATH)})

    for model_path in MODEL_ROOT.glob("*/*/model.pkl"):
        borough = model_path.parent.parent.name
        waste_type = model_path.parent.name
        try:
            with model_path.open("rb") as file:
                artifact = pickle.load(file)
            metadata_path = model_path.parent / "metadata.json"
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            if metadata.get("borough") != borough or metadata.get("waste_type") != waste_type:
                raise ValueError("Artifact metadata does not match model directory")
            if metadata.get("model_used") not in MODEL_NAMES:
                raise ValueError("Artifact contains an unsupported model name")
            if not isinstance(artifact, dict) or "model" not in artifact:
                raise ValueError("Persisted model artifact has an invalid format")
            artifact["metadata"] = metadata
            app.state.forecast_models[(borough.casefold(), waste_type)] = {
                "artifact": artifact,
                "metadata": metadata,
                "status": _model_status(metadata),
            }
        except (
            OSError,
            ValueError,
            KeyError,
            TypeError,
            pickle.UnpicklingError,
            json.JSONDecodeError,
            EOFError,
            ImportError,
            AttributeError,
        ):
            logger.exception(
                "forecast_model_artifact_load_failed",
                extra={"borough": borough, "waste_type": waste_type, "model_path": str(model_path)},
            )
    logger.info(
        "forecast_runtime_models_loaded",
        extra={"model_count": len(app.state.forecast_models), "model_root": str(MODEL_ROOT)},
    )


def _request_id(request: Request) -> str:
    return request.headers.get("x-request-id") or str(uuid.uuid4())


def _available_model_records(request: Request) -> list[dict[str, Any]]:
    registry = getattr(request.app.state, "forecast_models", {})
    records = []
    for (borough_key, waste_type), entry in sorted(registry.items()):
        metadata = entry["metadata"]
        records.append({
            "borough": metadata["borough"],
            "waste_type": waste_type,
            "model_used": metadata["model_used"],
            "trained_at": metadata["trained_at"],
            "data_through": metadata["data_through"],
            "status": entry["status"],
        })
    return records


@v1_router.get("/models")
async def list_forecast_models(request: Request) -> dict[str, Any]:
    records = _available_model_records(request)
    return {"models": records, "count": len(records)}


@v1_router.get("/health")
async def forecast_model_health(request: Request) -> dict[str, Any]:
    data = getattr(request.app.state, "forecast_data", None)
    if data is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Forecast data is unavailable.",
        )
    registry = getattr(request.app.state, "forecast_models", {})
    pairs = data[["borough", "waste_type"]].drop_duplicates().sort_values(["borough", "waste_type"])
    models = []
    for row in pairs.itertuples(index=False):
        borough = str(row.borough)
        waste_type = str(row.waste_type)
        entry = registry.get((borough.casefold(), waste_type))
        models.append({
            "borough": borough,
            "waste_type": waste_type,
            "status": entry["status"] if entry else "missing",
            "model_used": entry["metadata"]["model_used"] if entry else None,
            "trained_at": entry["metadata"]["trained_at"] if entry else None,
        })
    return {"models": models, "count": len(models)}


@v1_router.post("", response_model=WasteForecastOutput)
async def forecast_v1(payload: WasteForecastInput, request: Request) -> dict:
    started = time.perf_counter()
    request_id = _request_id(request)
    borough: str | None = None
    model_used: str | None = None
    data_quality: str | None = None
    latency_ms: float | None = None
    try:
        data = getattr(request.app.state, "forecast_data", None)
        if data is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Forecast runtime is unavailable.",
            )
        borough, requested_level = resolve_borough(data, payload.area_id)
        if borough is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Forecast area not found.")
        entry = getattr(request.app.state, "forecast_models", {}).get(
            (borough.casefold(), payload.waste_type)
        )
        if entry is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"No trained model for {borough}/{payload.waste_type}.",
            )
        if entry["status"] == "stale":
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=f"Model for {borough}/{payload.waste_type} is stale; retrain it.",
            )
        model_used = str(entry["metadata"]["model_used"])
        result = await asyncio.wait_for(
            asyncio.to_thread(
                predict_with_pretrained_model,
                getattr(request.app.state, "forecast_borough_data", data),
                borough,
                payload.waste_type,
                entry["artifact"],
                payload.horizon,
                requested_level,
            ),
            timeout=INFERENCE_TIMEOUT_SECONDS,
        )
        data_quality = str(result["data_quality"])
        return result
    except asyncio.TimeoutError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Forecast inference exceeded the 10-second timeout.",
        ) from exc
    except LookupError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception(
            "forecast_v1_inference_failed",
            extra={"request_id": request_id, "borough": borough, "waste_type": payload.waste_type},
        )
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Forecast inference failed.",
        ) from exc
    finally:
        latency_ms = round((time.perf_counter() - started) * 1000, 3)
        logger.info(
            "forecast_v1_request_completed",
            extra={
                "request_id": request_id,
                "borough": borough,
                "waste_type": payload.waste_type,
                "latency_ms": latency_ms,
                "model_used": model_used,
                "data_quality": data_quality,
            },
        )


@router.post("/forecast", response_model=WasteForecastOutput, deprecated=True)
def forecast_legacy(
    payload: WasteForecastInput,
    request: Request,
    response: Response,
) -> dict:
    response.headers["Deprecation"] = "true"
    response.headers["Link"] = '</v1/forecast>; rel="successor-version"'
    data = getattr(request.app.state, "forecast_data", None)
    if data is None:
        if not DATA_PATH.exists():
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Processed forecasting data is missing. Run scripts/prepare_data.py first.",
            )
        data = pd.read_csv(DATA_PATH, parse_dates=["month"])
    available_areas = sorted(data["area_id"].dropna().astype(str).unique())
    if payload.area_id not in available_areas:
        suggestions = available_areas[:5]
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=(
                f"Zone inconnue: '{payload.area_id}'. "
                "Utilisez une zone disponible, par exemple "
                f"{', '.join(suggestions)}."
            ),
        )
    area_types = sorted(
        data.loc[data["area_id"] == payload.area_id, "waste_type"].dropna().astype(str).unique()
    )
    if payload.waste_type not in area_types:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=(
                f"Type de déchet '{payload.waste_type}' indisponible pour la zone "
                f"'{payload.area_id}'. Types disponibles: {', '.join(area_types)}."
            ),
        )
    try:
        return predict_waste(data, payload.area_id, payload.waste_type, payload.horizon)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Impossible de calculer la prévision: {exc}",
        ) from exc


@router.api_route("/forecast", methods=["GET"], include_in_schema=False, deprecated=True)
def forecast_get_legacy() -> dict:
    raise HTTPException(
        status_code=status.HTTP_405_METHOD_NOT_ALLOWED,
        detail="Utilisez POST /v1/forecast avec area_id, waste_type et horizon.",
    )
