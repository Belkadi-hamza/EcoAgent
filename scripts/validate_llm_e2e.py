"""Validate five real-LLM orchestrator scenarios against a running EcoAgent API."""

from __future__ import annotations

import argparse
import asyncio
import base64
import io
import json
import logging
import sys
import time
from pathlib import Path
from typing import Any
from uuid import uuid4

import httpx
import openai
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.agents.routing.synthetic import generate_synthetic_request
from backend.core.config import settings
from backend.orchestration.llm import llm_is_configured

logger = logging.getLogger("llm_e2e")
MAX_TOKENS_PER_CONVERSATION = 10_000
MAX_TOTAL_COST_USD = 0.50
REQUIRED_SCENARIOS: dict[str, tuple[str, set[str]]] = {
    "forecast": ("forecast", {"forecast"}),
    "routing": ("routing", {"routing"}),
    "classification": ("classification", {"classification"}),
    "circularity": ("circularity", {"circularity"}),
    "multi_agent": ("multi_agent", {"forecast", "routing"}),
}


def _classification_image_base64() -> str:
    image = Image.new("RGB", (192, 192), "#d8ead2")
    draw = ImageDraw.Draw(image)
    draw.rectangle((66, 42, 126, 155), fill="#1e6d9d", outline="#163d50", width=5)
    draw.rectangle((80, 28, 112, 48), fill="#1e6d9d", outline="#163d50", width=4)
    draw.ellipse((75, 88, 117, 130), outline="#d3eaf2", width=5)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def _routing_payload() -> dict[str, Any]:
    request = generate_synthetic_request(n_points=20, n_vehicles=4, seed=42)
    return request.model_dump(mode="json")


def _scenarios() -> list[tuple[str, str, str, dict[str, Any] | None]]:
    routing = json.dumps(_routing_payload(), ensure_ascii=False, separators=(",", ":"))
    forecast_context = (
        "Pour ce test d'intégration, prévois le flux refuse pour le borough Brooklyn "
        "sur un horizon de 1 mois, à partir de la période la plus récente disponible. "
        "Juin 2025 est une période historique; ne présente pas cette prévision future "
        "comme une observation de juin 2025."
    )
    routing_context = (
        "Pour ce test d'intégration, optimise les 20 points de cette requête "
        "entièrement synthétique de Casablanca, sans les décrire comme des lieux réels: "
        f"{routing}"
    )
    return [
        (
            "forecast",
            "Combien de déchets à Brooklyn en juin 2025 ? " + forecast_context,
            "forecast",
            None,
        ),
        (
            "routing",
            "Optimise une tournée pour 20 points. " + routing_context,
            "routing",
            None,
        ),
        (
            "classification",
            "Classe cette image générée artificiellement pour valider l'intégration. "
            "Ne prétends pas qu'elle représente une photo réelle.",
            "classification",
            {"image_base64": _classification_image_base64()},
        ),
        (
            "circularity",
            "Évalue circularité : 3000 kg recyclés, 5000 kg enfouis. "
            "Pour ce test, utilise la période 2026-01.",
            "circularity",
            None,
        ),
        (
            "multi_agent",
            "Prévois Brooklyn ET optimise une tournée. Pour la prévision, utilise "
            "refuse et un horizon de 1 mois à partir des données les plus récentes "
            "(juin 2025 est historique, pas la cible). Pour la tournée, utilise "
            "exactement ces 20 points synthétiques de Casablanca: "
            f"{routing}",
            "multi_agent",
            None,
        ),
    ]


async def run_validation(base_url: str) -> list[dict[str, Any]]:
    if not llm_is_configured():
        logger.error("LLM real validation deferred: OPENAI_API_KEY is not configured.")
        return []

    timeout = httpx.Timeout(35.0, connect=3.0)
    records: list[dict[str, Any]] = []
    cumulative_tokens = 0
    cumulative_cost = 0.0
    async with httpx.AsyncClient(base_url=base_url.rstrip("/"), timeout=timeout) as client:
        health_response = await client.get("/v1/orchestrate/health")
        health_response.raise_for_status()
        health = health_response.json()
        if health.get("status") != "ready":
            raise RuntimeError(f"Orchestrator health is not ready: {health!r}")
        if health.get("llm_provider") not in {"openai", "groq"} or not health.get("model"):
            raise RuntimeError("The live health response does not identify its LLM provider/model.")

        logger.info(
            "provider=%s model=%s openai_sdk=%s max_completion_tokens_per_request=%d "
            "max_cost_per_request_usd=%.4f",
            health["llm_provider"],
            health["model"],
            openai.__version__,
            settings.openai_max_tokens_per_request,
            settings.max_cost_per_request,
        )
        for name, message, expected_intent, extra in _scenarios():
            started = time.perf_counter()
            payload: dict[str, Any] = {
                "message": message,
                "conversation_id": str(uuid4()),
            }
            if extra:
                payload.update(extra)
            response = await client.post("/v1/orchestrate/chat", json=payload)
            response.raise_for_status()
            elapsed = time.perf_counter() - started
            result = response.json()
            tokens = int(result.get("tokens_used", 0))
            cost = float(result.get("estimated_cost_usd", 0.0))
            agents = set(result.get("agents_used", []))
            expected_agents = REQUIRED_SCENARIOS[name][1]
            record = {
                "scenario": name,
                "intent": result.get("intent"),
                "agents_used": sorted(agents),
                "latency_seconds": round(elapsed, 3),
                "tokens_used": tokens,
                "estimated_cost_usd": round(cost, 8),
                "needs_clarification": result.get("needs_clarification", False),
                "errors": result.get("errors", []),
            }
            logger.info("%s", json.dumps(record, ensure_ascii=False))

            if tokens > MAX_TOKENS_PER_CONVERSATION:
                raise RuntimeError(
                    f"{name}: usage {tokens} exceeds the 10,000-token conversation limit."
                )
            if cost > settings.max_cost_per_request:
                raise RuntimeError(
                    f"{name}: estimated cost ${cost:.6f} exceeds the per-request budget."
                )
            cumulative_tokens += tokens
            cumulative_cost += cost
            if cumulative_cost > MAX_TOTAL_COST_USD:
                raise RuntimeError(
                    f"Stopped after {name}: total estimated cost ${cumulative_cost:.6f} "
                    "exceeds the $0.50 validation budget."
                )
            if elapsed >= 30:
                raise RuntimeError(f"{name}: latency {elapsed:.2f}s exceeded 30 seconds.")
            if result.get("intent") != expected_intent or agents != expected_agents:
                raise RuntimeError(
                    f"{name}: expected intent={expected_intent!r}, agents={sorted(expected_agents)}; "
                    f"received intent={result.get('intent')!r}, agents={sorted(agents)}, "
                    f"needs_clarification={result.get('needs_clarification')}, "
                    f"errors={result.get('errors')}"
                )
            records.append(record)

    logger.info(
        "validated_scenarios=%d total_tokens=%d total_estimated_cost_usd=%.8f",
        len(records),
        cumulative_tokens,
        cumulative_cost,
    )
    return records


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--base-url",
        default="http://127.0.0.1:8000",
        help="Base URL of the running EcoAgent API.",
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    try:
        records = asyncio.run(run_validation(args.base_url))
    except (httpx.HTTPError, RuntimeError) as exc:
        logger.error("Real LLM validation failed: %s", exc)
        return 1
    if records:
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
