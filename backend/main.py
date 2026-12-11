from fastapi import FastAPI

from backend.api.forecast import router as forecast_router
from backend.core.config import settings

app = FastAPI(title=settings.app_name, version="0.1.0")
app.include_router(forecast_router)


@app.get("/health", tags=["system"])
def health() -> dict[str, str]:
    return {"status": "ok", "app": settings.app_name, "environment": settings.app_env}
