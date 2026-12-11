from pathlib import Path
import logging

import pandas as pd
from fastapi import APIRouter, HTTPException, status

from backend.agents.forecasting.service import predict_waste
from backend.schemas.agents import WasteForecastInput, WasteForecastOutput

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/agents", tags=["forecasting"])
ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "data/processed/waste_monthly_long.csv"


@router.post("/forecast", response_model=WasteForecastOutput)
def forecast(payload: WasteForecastInput) -> dict:
    logger.info(
        "forecast_api_request_received",
        extra={
            "area_id": payload.area_id,
            "waste_type": payload.waste_type,
            "horizon_months": payload.horizon,
        },
    )
    if not DATA_PATH.exists():
        logger.error("forecast_processed_data_missing", extra={"data_path": str(DATA_PATH)})
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Processed forecasting data is missing. Run scripts/prepare_data.py first.",
        )

    data = pd.read_csv(DATA_PATH, parse_dates=["month"])
    logger.info("forecast_api_data_loaded", extra={"rows": len(data), "data_path": str(DATA_PATH)})

    available_areas = sorted(data["area_id"].dropna().astype(str).unique())
    available_types = sorted(data["waste_type"].dropna().astype(str).unique())

    if payload.area_id not in available_areas:
        suggestions = available_areas[:5]
        logger.warning(
            "forecast_api_unknown_area",
            extra={"area_id": payload.area_id, "available_area_count": len(available_areas)},
        )
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=(
                f"Zone inconnue: '{payload.area_id}'. "
                "Utilisez une zone disponible, par exemple "
                f"{', '.join(suggestions)}."
            ),
        )

    area_types = sorted(data.loc[
        data["area_id"] == payload.area_id,
        "waste_type",
    ].dropna().astype(str).unique())
    if payload.waste_type not in area_types:
        logger.warning(
            "forecast_api_unavailable_waste_type",
            extra={"area_id": payload.area_id, "waste_type": payload.waste_type},
        )
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=(
                f"Type de déchet '{payload.waste_type}' indisponible pour la zone "
                f"'{payload.area_id}'. Types disponibles: {', '.join(area_types)}."
            ),
        )

    try:
        return predict_waste(
            data,
            area_id=payload.area_id,
            waste_type=payload.waste_type,
            horizon_months=payload.horizon,
        )
    except ValueError as exc:
        logger.warning(
            "forecast_api_request_unprocessable",
            extra={"area_id": payload.area_id, "waste_type": payload.waste_type, "reason": str(exc)},
        )
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Impossible de calculer la prévision: {exc}",
        ) from exc


@router.api_route("/forecast", methods=["GET"], include_in_schema=False)
def forecast_get_not_allowed() -> dict:
    raise HTTPException(
        status_code=status.HTTP_405_METHOD_NOT_ALLOWED,
        detail="Utilisez POST /agents/forecast avec un corps JSON contenant area_id, waste_type et horizon.",
    )
