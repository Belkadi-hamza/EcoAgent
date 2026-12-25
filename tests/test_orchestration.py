from __future__ import annotations

import asyncio
import json
import time
from types import SimpleNamespace
import httpx
import pytest

from backend.agents.routing.schemas import RoutingRequest
from backend.orchestration.graph import build_graph
from backend.orchestration.llm import LLMResult, OpenAIChatClient
from backend.orchestration.tools import (
    TOOL_TIMEOUTS,
    ToolError,
    _post_json,
    classify_image,
    compute_circularity,
    forecast_waste,
    optimize_routes,
)


class MockLLM:
    def __init__(self, *responses: str | Exception) -> None:
        self.responses = list(responses)
        self.prompts: list[str] = []

    async def complete(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        max_completion_tokens: int,
    ) -> LLMResult:
        assert max_completion_tokens > 0
        self.prompts.append(f"{system_prompt}\n{user_prompt}")
        if not self.responses:
            raise AssertionError("Unexpected LLM call.")
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return LLMResult(content=response, tokens_used=12)


def _plan(
    intent: str,
    calls: list[dict] | None = None,
    *,
    needs_clarification: bool = False,
    question: str | None = None,
) -> str:
    return json.dumps(
        {
            "intent": intent,
            "calls": calls or [],
            "needs_clarification": needs_clarification,
            "clarification_question": question,
        }
    )


def _forecast_result(data_quality: str = "ok") -> dict:
    return {
        "agent": "forecasting_generation",
        "area_id": "Bronx_1",
        "waste_type": "refuse",
        "unit": "kg",
        "frequency": "monthly",
        "horizon_months": 3,
        "predictions": [{"month": "2024-01-01", "predicted_kg": 120.0}],
        "evaluation": {"n_train": 36, "n_test": 3, "mae_kg": 5.0, "wape": 0.1},
        "model_comparison": {
            "n_train": 36,
            "n_test": 3,
            "holdout_start": "2023-10-01",
            "holdout_end": "2023-12-01",
            "models": {
                "seasonal_naive": {
                    "mae_kg": 5.0,
                    "wape": 0.1,
                    "predictions": [110.0, 115.0, 120.0],
                }
            },
            "selected_model": "seasonal_naive",
        },
        "selected_model": "seasonal_naive",
        "model": "seasonal_naive",
        "model_used": "seasonal_naive",
        "provenance": "public_nyc_dsny",
        "limitations": ["NYC DSNY public data"],
        "data_quality": data_quality,
        "n_missing_months": 0,
        "schema_version": "1.0",
        "forecast_level": "district",
        "forecast_area_id": "Bronx_1",
        "is_partial_aggregate": False,
    }


def _circularity_result() -> dict:
    return {
        "metrics": {
            "recycling_rate": 0.3,
            "recovery_rate": 0.3,
            "landfill_rate": 0.7,
            "diversion_rate": 0.3,
            "total_kg": 10.0,
            "period": "2024-01",
        },
        "weak_points": ["High landfill dependency"],
        "recommendations": ["Improve diversion."],
        "data_quality": "partial",
        "is_synthetic": False,
        "schema_version": "1.0",
    }


def _run_graph(graph, message: str, **kwargs):
    return asyncio.run(
        graph.ainvoke(
            {
                "message": message,
                "messages": [],
                **kwargs,
            }
        )
    )


def test_intent_detection_forecast() -> None:
    message = "Prévois refuse pour Bronx_1 sur horizon 3 mois."
    llm = MockLLM(
        _plan(
            "forecast",
            [
                {
                    "agent": "forecast",
                    "arguments": {
                        "area_id": "Bronx_1",
                        "waste_type": "refuse",
                        "horizon": 3,
                    },
                }
            ],
        ),
        "Prévision issue de l'agent forecasting.",
    )
    graph = build_graph(
        llm_client=llm,
        tools={"forecast": lambda **_: asyncio.sleep(0, result=_forecast_result())},
    )

    result = _run_graph(graph, message)

    assert result["intent"] == "forecast"
    assert result["agents_used"] == ["forecast"]
    assert result["results"]["forecast"]["predictions"][0]["predicted_kg"] == 120.0


def test_intent_detection_routing() -> None:
    request = {
        "depot": {"id": "d1", "name": "Depot", "lat": 33.59, "lon": -7.62},
        "points": [
            {
                "id": "p1",
                "name": "Point 1",
                "lat": 33.60,
                "lon": -7.61,
                "expected_kg": 10,
                "priority": "normal",
            }
        ],
        "vehicles": [{"id": "v1", "capacity_kg": 100, "max_stops": 20, "available": True}],
        "objective": "distance",
        "data_source": "synthetic",
    }
    message = json.dumps(request)
    llm = MockLLM(
        _plan("routing", [{"agent": "routing", "arguments": request}]),
        "L'agent routing a traité la requête.",
    )
    called: list[str] = []

    async def routing_tool(parsed_request) -> dict:
        called.append(parsed_request.depot.id)
        return {}

    result = _run_graph(
        build_graph(llm_client=llm, tools={"routing": routing_tool}), message
    )

    assert result["intent"] == "routing"
    assert called == ["d1"]


def test_classification_intent_uses_separate_image_attachment() -> None:
    llm = MockLLM(
        _plan("classification", [{"agent": "classification", "arguments": {}}]),
        "La classification est issue du modèle.",
    )
    calls: list[str] = []

    async def classifier(image_base64: str) -> dict:
        calls.append(image_base64)
        return {}

    result = _run_graph(
        build_graph(llm_client=llm, tools={"classification": classifier}),
        "Classe cette image.",
        image_base64="aGVsbG8=",
    )

    assert result["intent"] == "classification"
    assert calls == ["aGVsbG8="]


def test_circularity_intent_dispatches_valid_explicit_flows() -> None:
    message = "Évalue 2024-01: recycled 3 kg, landfilled 7 kg."
    llm = MockLLM(
        _plan(
            "circularity",
            [
                {
                    "agent": "circularity",
                    "arguments": {
                        "period": "2024-01",
                        "flows_kg": {"recycled": 3, "landfilled": 7},
                    },
                }
            ],
        ),
        "La période présente un taux d'enfouissement élevé.",
    )
    result = _run_graph(
        build_graph(
            llm_client=llm,
            tools={"circularity": lambda **_: asyncio.sleep(0, result=_circularity_result())},
        ),
        message,
    )

    assert result["intent"] == "circularity"
    assert result["agents_used"] == ["circularity"]
    assert result["results"]["circularity"]["data_quality"] == "partial"


def test_multi_agent_parallel_execution() -> None:
    message = (
        "Prévois refuse pour Bronx_1 sur horizon 3 mois et "
        "évalue 2024-01 recycled 3 kg landfilled 7 kg."
    )
    plan = _plan(
        "multi_agent",
        [
            {
                "agent": "forecast",
                "arguments": {"area_id": "Bronx_1", "waste_type": "refuse", "horizon": 3},
            },
            {
                "agent": "circularity",
                "arguments": {
                    "period": "2024-01",
                    "flows_kg": {"recycled": 3, "landfilled": 7},
                },
            },
        ],
    )
    llm = MockLLM(plan, "Les deux agents ont fourni des résultats.")
    started_tools: list[float] = []
    completed_tools: list[float] = []

    async def delayed(result: dict) -> dict:
        started_tools.append(time.perf_counter())
        await asyncio.sleep(0.08)
        completed_tools.append(time.perf_counter())
        return result

    result = _run_graph(
        build_graph(
            llm_client=llm,
            tools={
                "forecast": lambda **_: delayed(_forecast_result()),
                "circularity": lambda **_: delayed(_circularity_result()),
            },
        ),
        message,
    )

    assert set(result["agents_used"]) == {"forecast", "circularity"}
    assert len(started_tools) == 2
    assert max(started_tools) < min(completed_tools)


def test_missing_parameters_require_clarification_without_tools() -> None:
    llm = MockLLM(
        _plan(
            "forecast",
            needs_clarification=True,
            question="Quel secteur et quel horizon souhaitez-vous prévoir ?",
        )
    )
    called = False

    async def tool(**_) -> dict:
        nonlocal called
        called = True
        return {}

    result = _run_graph(
        build_graph(llm_client=llm, tools={"forecast": tool}),
        "Prévois les déchets.",
    )

    assert result["needs_clarification"] is True
    assert "Quel secteur" in result["final_response"]
    assert called is False


def test_multi_agent_without_parameters_asks_instead_of_inventing() -> None:
    llm = MockLLM(
        _plan(
            "multi_agent",
            needs_clarification=True,
            question="Précisez le secteur, l'horizon et les données de tournée.",
        )
    )
    result = _run_graph(
        build_graph(llm_client=llm),
        "Prévois les déchets ET optimise les tournées.",
    )
    assert result["intent"] == "multi_agent"
    assert result["agents_used"] == []
    assert result["needs_clarification"] is True


def test_invalid_agent_output_is_reported_gracefully() -> None:
    llm = MockLLM(
        _plan(
            "forecast",
            [
                {
                    "agent": "forecast",
                    "arguments": {"area_id": "Bronx_1", "waste_type": "refuse", "horizon": 3},
                }
            ],
        )
    )
    result = _run_graph(
        build_graph(llm_client=llm, tools={"forecast": lambda **_: asyncio.sleep(0, result={})}),
        "Prévois refuse pour Bronx_1 sur horizon 3.",
    )
    assert result["results"] == {}
    assert result["errors"][0]["stage"] == "validate_outputs"


def test_partial_forecast_quality_reaches_response_context() -> None:
    llm = MockLLM(
        _plan(
            "forecast",
            [
                {
                    "agent": "forecast",
                    "arguments": {"area_id": "Bronx_1", "waste_type": "refuse", "horizon": 3},
                }
            ],
        ),
        "La prévision est interpolée; tenez compte des mois manquants.",
    )
    result = _run_graph(
        build_graph(
            llm_client=llm,
            tools={"forecast": lambda **_: asyncio.sleep(0, result=_forecast_result("interpolated"))},
        ),
        "Prévois refuse pour Bronx_1 sur horizon 3.",
    )
    assert result["results"]["forecast"]["data_quality"] == "interpolated"
    assert "interpolée" in result["final_response"]


def test_numeric_hallucination_is_replaced_with_grounded_output() -> None:
    llm = MockLLM(
        _plan(
            "forecast",
            [
                {
                    "agent": "forecast",
                    "arguments": {"area_id": "Bronx_1", "waste_type": "refuse", "horizon": 3},
                }
            ],
        ),
        "La prévision est de 999 tonnes.",
    )
    result = _run_graph(
        build_graph(
            llm_client=llm,
            tools={"forecast": lambda **_: asyncio.sleep(0, result=_forecast_result())},
        ),
        "Prévois refuse pour Bronx_1 sur horizon 3.",
    )
    assert "999" not in result["final_response"]
    assert "120.0" in result["final_response"]


def test_llm_failure_returns_structured_graceful_response() -> None:
    llm = MockLLM(RuntimeError("provider unavailable"))
    result = _run_graph(build_graph(llm_client=llm), "Prévois refuse.")
    assert "pas pu analyser" in result["final_response"]
    assert result["errors"][0]["stage"] == "analyze_intent"
    assert result["results"] == {}


def test_openai_client_caps_completion_and_estimates_usage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from backend.core.config import settings
    from backend.orchestration import llm

    requests: list[dict] = []

    class FakeCompletions:
        async def create(self, **kwargs):
            requests.append(kwargs)
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content='{"ok":true}'))],
                usage=SimpleNamespace(
                    prompt_tokens=100,
                    completion_tokens=20,
                    total_tokens=120,
                ),
                model="gpt-4o-mini",
            )

    class FakeOpenAI:
        def __init__(self, **_kwargs) -> None:
            self.chat = SimpleNamespace(completions=FakeCompletions())

    monkeypatch.setattr(llm, "AsyncOpenAI", FakeOpenAI)
    monkeypatch.setattr(settings, "llm_provider", "openai")
    monkeypatch.setattr(settings, "openai_api_key", "test-key")
    client = OpenAIChatClient()
    result = asyncio.run(
        client.complete("system", "user", max_completion_tokens=250)
    )

    assert requests[0]["max_tokens"] == 250
    assert result.tokens_used == 120
    assert result.prompt_tokens == 100
    assert result.completion_tokens == 20
    assert result.model == "gpt-4o-mini"
    assert result.estimated_cost_usd > 0


def test_openai_client_rejects_call_above_cost_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from backend.core.config import settings
    from backend.orchestration import llm

    calls = 0

    class FakeCompletions:
        async def create(self, **_kwargs):
            nonlocal calls
            calls += 1
            raise AssertionError("Budget preflight should reject before the API call.")

    class FakeOpenAI:
        def __init__(self, **_kwargs) -> None:
            self.chat = SimpleNamespace(completions=FakeCompletions())

    monkeypatch.setattr(llm, "AsyncOpenAI", FakeOpenAI)
    monkeypatch.setattr(settings, "llm_provider", "openai")
    monkeypatch.setattr(settings, "openai_api_key", "test-key")
    monkeypatch.setattr(settings, "max_cost_per_request", 1e-12)
    client = OpenAIChatClient()

    with pytest.raises(RuntimeError, match="estimated LLM call cost"):
        asyncio.run(client.complete("system", "user", max_completion_tokens=250))
    assert calls == 0


def test_tool_timeout_has_one_network_retry() -> None:
    calls = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        raise httpx.ReadTimeout("delayed", request=request)

    async def invoke() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            await forecast_waste("Bronx_1", "refuse", 3, client=client)

    with pytest.raises(ToolError, match="timed out"):
        asyncio.run(invoke())
    assert calls == 2
    assert TOOL_TIMEOUTS["forecast"] == 10.0


def test_tool_retries_network_error_once() -> None:
    calls = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise httpx.ConnectError("connection reset", request=request)
        return httpx.Response(200, json={"ok": True})

    async def invoke() -> dict:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            return await _post_json("unit-test", "/test", {}, timeout=1, client=client)

    assert asyncio.run(invoke()) == {"ok": True}
    assert calls == 2


def test_tool_does_not_retry_client_errors() -> None:
    calls = 0

    async def handler(_: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(422, json={"detail": "invalid"})

    async def invoke() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            await _post_json("unit-test", "/test", {}, timeout=1, client=client)

    with pytest.raises(ToolError) as error:
        asyncio.run(invoke())
    assert error.value.status_code == 422
    assert calls == 1


def test_http_wrappers_call_each_versioned_agent_route() -> None:
    paths: list[str] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        paths.append(request.url.path)
        return httpx.Response(200, json={"ok": True})

    routing_request = RoutingRequest.model_validate(
        {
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
    )

    async def invoke() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            assert (await forecast_waste("Bronx_1", "refuse", 3, client=client))["ok"]
            assert (await optimize_routes(routing_request, client=client))["ok"]
            assert (await classify_image("aGVsbG8=", client=client))["ok"]
            assert (
                await compute_circularity(
                    "2024-01",
                    {"recycled": 3, "landfilled": 7},
                    client=client,
                )
            )["ok"]

    asyncio.run(invoke())

    assert paths == [
        "/v1/forecast",
        "/v1/routing/optimize",
        "/v1/classification/classify",
        "/v1/circularity/evaluate",
    ]
