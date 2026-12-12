from contextlib import asynccontextmanager

from fastapi import FastAPI

from backend.api.classification import (
    load_classification_runtime,
    router as classification_router,
)
from backend.api.circularity import router as circularity_router
from backend.api.orchestrate import router as orchestrate_router
from backend.api.forecast import load_forecast_runtime
from backend.api.forecast import router as forecast_router
from backend.api.forecast import v1_router as forecast_v1_router
from backend.api.routing import router as routing_router
from backend.agents.routing.service import get_solver_version
from backend.core.config import settings


@asynccontextmanager
async def lifespan(app: FastAPI):
    get_solver_version()
    load_forecast_runtime(app)
    load_classification_runtime(app)
    yield
    app.state.forecast_models = {}
    app.state.forecast_data = None
    app.state.forecast_borough_data = None


app = FastAPI(title=settings.app_name, version="1.0.0", lifespan=lifespan)
app.include_router(forecast_router)
app.include_router(forecast_v1_router)
app.include_router(routing_router)
app.include_router(classification_router)
app.include_router(circularity_router)
app.include_router(orchestrate_router)


@app.get("/health", tags=["system"])
def health() -> dict[str, str]:
    return {"status": "ok", "app": settings.app_name, "environment": settings.app_env}
