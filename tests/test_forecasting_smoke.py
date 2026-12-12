import signal

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from backend.main import app


@pytest.mark.slow
def test_real_refuse_forecast_smoke_for_each_borough():
    from backend.api.forecast import DATA_PATH

    data_path = DATA_PATH
    if not data_path.exists():
        pytest.skip(
            "Run `./.venv311/bin/python scripts/prepare_data.py` "
            "before the real-data smoke test"
        )

    data = pd.read_csv(data_path, usecols=["borough", "area_id", "waste_type", "quantity_kg"])
    refuse = data[data["waste_type"] == "refuse"]
    borough_areas = {
        borough: sorted(
            group.loc[group["quantity_kg"].notna(), "area_id"].dropna().astype(str).unique()
        )[0]
        for borough, group in refuse.groupby("borough")
        if group["quantity_kg"].notna().any()
    }
    expected_boroughs = {"Bronx", "Brooklyn", "Manhattan", "Queens", "Staten Island"}
    assert set(borough_areas) == expected_boroughs

    def timeout_handler(_signum, _frame):
        raise TimeoutError("Real-data forecasting smoke test exceeded 60 seconds")

    previous_handler = signal.signal(signal.SIGALRM, timeout_handler)
    signal.alarm(60)
    try:
        with TestClient(app) as client:
            for borough in sorted(expected_boroughs):
                response = client.post(
                    "/agents/forecast",
                    json={
                        "area_id": borough_areas[borough],
                        "waste_type": "refuse",
                        "horizon": 3,
                    },
                )

                assert response.status_code == 200, f"{borough}: {response.text}"
                payload = response.json()
                assert payload["data_quality"] in {"ok", "interpolated", "fallback"}
                if payload["data_quality"] == "fallback":
                    assert payload["forecast_level"] in {"borough", "city"}
                else:
                    assert payload["forecast_level"] == "district"
                assert len(payload["predictions"]) == 3
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous_handler)
