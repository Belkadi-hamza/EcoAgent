"""Run five deterministic mock-LLM orchestration scenarios; no network calls."""

from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.orchestration.graph import build_graph
from backend.orchestration.llm import LLMResult

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger("orchestrator_e2e")


class ScenarioLLM:
    def __init__(self, plan: dict[str, Any]) -> None:
        self.responses = [
            json.dumps(plan),
            "Les agents EcoAgent ont traité la demande mockée.",
        ]
        self.tokens = 0

    async def complete(
        self,
        _system_prompt: str,
        _user_prompt: str,
        *,
        max_completion_tokens: int,
    ) -> LLMResult:
        if max_completion_tokens <= 0:
            raise ValueError("Completion token allowance must be positive.")
        self.tokens += 12
        return LLMResult(self.responses.pop(0), tokens_used=12)


def forecast_output() -> dict[str, Any]:
    return {
        "agent": "forecasting_generation",
        "area_id": "Bronx_1",
        "waste_type": "refuse",
        "unit": "kg",
        "frequency": "monthly",
        "horizon_months": 3,
        "predictions": [{"month": "2024-01-01", "predicted_kg": 120}],
        "evaluation": {"n_train": 36, "n_test": 3, "mae_kg": 5, "wape": 0.1},
        "model_comparison": {
            "n_train": 36,
            "n_test": 3,
            "holdout_start": "2023-10-01",
            "holdout_end": "2023-12-01",
            "models": {
                "seasonal_naive": {
                    "mae_kg": 5,
                    "wape": 0.1,
                    "predictions": [110, 115, 120],
                }
            },
            "selected_model": "seasonal_naive",
        },
        "selected_model": "seasonal_naive",
        "model": "seasonal_naive",
        "model_used": "seasonal_naive",
        "provenance": "public_nyc_dsny",
        "limitations": ["Mock result for orchestration wiring only."],
        "data_quality": "ok",
        "n_missing_months": 0,
        "forecast_level": "district",
    }


def routing_output() -> dict[str, Any]:
    return {
        "routes": [],
        "total_distance_km": 0,
        "total_duration_min": 0,
        "algorithm": "mock",
        "solve_time_ms": 0,
        "data_source": "synthetic",
        "unassigned_points": [],
        "partial": False,
    }


def classification_output() -> dict[str, Any]:
    classes = [
        "glass", "paper", "cardboard", "plastic",
        "metal", "organic", "trash", "unknown",
    ]
    return {
        "predictions": [{"category": "plastic", "confidence": 0.9}],
        "top_category": "plastic",
        "top_confidence": 0.9,
        "needs_review": False,
        "review_threshold": 0.6,
        "model_version": "mock",
        "trained_classes": classes,
        "missing_classes": [],
        "dataset_provenance": "taco_v1",
        "is_synthetic": False,
    }


def circularity_output() -> dict[str, Any]:
    return {
        "metrics": {
            "recycling_rate": 0.3,
            "recovery_rate": 0.3,
            "landfill_rate": 0.7,
            "diversion_rate": 0.3,
            "total_kg": 10,
            "period": "2024-01",
        },
        "weak_points": ["High landfill dependency"],
        "recommendations": ["Improve diversion."],
        "data_quality": "partial",
        "is_synthetic": False,
    }


async def circularity_tool(**_: Any) -> dict[str, Any]:
    return circularity_output()


async def forecast_tool(**_: Any) -> dict[str, Any]:
    return forecast_output()


async def routing_tool(_request) -> dict[str, Any]:
    return routing_output()


async def classification_tool(image_base64: str) -> dict[str, Any]:
    if not image_base64:
        raise ValueError("The mock scenario needs a non-empty image attachment.")
    return classification_output()


def plan(intent: str, calls: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "intent": intent,
        "calls": calls,
        "needs_clarification": False,
        "clarification_question": None,
    }


def scenarios() -> list[tuple[str, str, dict[str, Any], dict[str, Any], set[str]]]:
    routing_request = {
        "depot": {"id": "d1", "name": "Depot", "lat": 33.59, "lon": -7.62},
        "points": [
            {
                "id": "p1",
                "name": "Point 1",
                "lat": 33.60,
                "lon": -7.61,
                "expected_kg": 10,
            }
        ],
        "vehicles": [{"id": "v1", "capacity_kg": 100}],
        "data_source": "synthetic",
    }
    forecast_call = {
        "agent": "forecast",
        "arguments": {"area_id": "Bronx_1", "waste_type": "refuse", "horizon": 3},
    }
    circularity_call = {
        "agent": "circularity",
        "arguments": {
            "period": "2024-01",
            "flows_kg": {"recycled": 3, "landfilled": 7},
        },
    }
    return [
        (
            "forecast",
            "Prévois refuse pour Bronx_1 sur horizon 3.",
            plan("forecast", [forecast_call]),
            {"forecast": forecast_tool},
            {"forecast"},
        ),
        (
            "routing",
            json.dumps(routing_request),
            plan("routing", [{"agent": "routing", "arguments": routing_request}]),
            {"routing": routing_tool},
            {"routing"},
        ),
        (
            "classification",
            "Classe cette image.",
            plan("classification", [{"agent": "classification", "arguments": {}}]),
            {"classification": classification_tool},
            {"classification"},
        ),
        (
            "circularity",
            "Évalue 2024-01: recycled 3 kg, landfilled 7 kg.",
            plan("circularity", [circularity_call]),
            {"circularity": circularity_tool},
            {"circularity"},
        ),
        (
            "multi",
            "Prévois refuse pour Bronx_1 sur horizon 3 et évalue "
            "2024-01 recycled 3 kg landfilled 7 kg.",
            plan("multi_agent", [forecast_call, circularity_call]),
            {"forecast": forecast_tool, "circularity": circularity_tool},
            {"forecast", "circularity"},
        ),
    ]


async def run_scenarios() -> None:
    for name, message, intent_plan, tools, expected_agents in scenarios():
        llm = ScenarioLLM(intent_plan)
        graph = build_graph(llm_client=llm, tools=tools)
        extra: dict[str, Any] = {}
        if name == "classification":
            extra["image_base64"] = "aGVsbG8="
        result = await graph.ainvoke({"message": message, "messages": [], **extra})
        actual_agents = set(result.get("agents_used", []))
        if actual_agents != expected_agents:
            raise AssertionError(
                f"{name}: expected {expected_agents}, received {actual_agents}; "
                f"errors={result.get('errors')}"
            )
        if not result.get("final_response"):
            raise AssertionError(f"{name}: empty response")
        logger.info(
            "%s: validated agents=%s tokens_used=%d",
            name,
            sorted(actual_agents),
            result.get("tokens_used", 0),
        )
    logger.info("All five mock orchestration scenarios passed.")


if __name__ == "__main__":
    asyncio.run(run_scenarios())
