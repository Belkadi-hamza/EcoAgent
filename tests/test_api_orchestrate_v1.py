from __future__ import annotations

import asyncio
from collections.abc import Generator

import pytest
from fastapi.testclient import TestClient

from backend.api import orchestrate
from backend.main import app


class FakeGraph:
    def __init__(self, result: dict | None = None, delay: float = 0) -> None:
        self.result = result or {
            "final_response": "Prévision issue de l'agent forecasting.",
            "agents_used": ["forecast"],
            "results": {},
            "intent": "forecast",
            "needs_clarification": False,
            "errors": [],
            "tokens_used": 10,
        }
        self.delay = delay
        self.inputs: list[dict] = []

    async def ainvoke(self, state: dict) -> dict:
        self.inputs.append(state)
        if self.delay:
            await asyncio.sleep(self.delay)
        return self.result


@pytest.fixture
def api_client() -> Generator[TestClient, None, None]:
    with TestClient(app) as client:
        yield client


def test_chat_simple_forecast(api_client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    graph = FakeGraph()
    monkeypatch.setattr(orchestrate, "get_compiled_graph", lambda: graph)

    response = api_client.post(
        "/v1/orchestrate/chat",
        json={"message": "Prévois refuse pour Bronx_1 sur horizon 3."},
    )

    assert response.status_code == 200
    assert "Prévision" in response.json()["response"]
    assert response.json()["agents_used"] == ["forecast"]


def test_chat_multi_agent(api_client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    graph = FakeGraph(
        {
            "final_response": "Résultats de deux agents.",
            "agents_used": ["forecast", "circularity"],
            "results": {},
            "intent": "multi_agent",
            "needs_clarification": False,
            "errors": [],
            "tokens_used": 20,
        }
    )
    monkeypatch.setattr(orchestrate, "get_compiled_graph", lambda: graph)

    response = api_client.post(
        "/v1/orchestrate/chat",
        json={"message": "Prévois et évalue la circularité."},
    )

    assert response.status_code == 200
    assert len(response.json()["agents_used"]) == 2


def test_chat_clarification_needed(api_client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    graph = FakeGraph(
        {
            "final_response": "Quel secteur et quel horizon ?",
            "agents_used": [],
            "results": {},
            "intent": "forecast",
            "needs_clarification": True,
            "errors": [],
            "tokens_used": 5,
        }
    )
    monkeypatch.setattr(orchestrate, "get_compiled_graph", lambda: graph)

    response = api_client.post(
        "/v1/orchestrate/chat",
        json={"message": "Prévois les déchets."},
    )

    assert response.status_code == 200
    assert response.json()["needs_clarification"] is True
    assert "horizon" in response.json()["response"]


def test_health_ready(api_client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(orchestrate, "get_compiled_graph", lambda: object())
    monkeypatch.setattr(orchestrate, "llm_is_configured", lambda: True)

    async def all_ready() -> list[dict[str, str]]:
        return [
            {"name": name, "status": "ready"}
            for name in ("forecast", "routing", "classification", "circularity")
        ]

    monkeypatch.setattr(orchestrate, "check_agent_health", all_ready)

    response = api_client.get("/v1/orchestrate/health")

    assert response.status_code == 200
    assert response.json()["status"] == "ready"
    assert len(response.json()["agents"]) == 4
    assert response.json()["llm_provider"] == "openai"
    assert response.json()["model"] == orchestrate.settings.openai_model
    assert response.json()["reason"] is None


def test_health_unavailable_without_llm_key(
    api_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(orchestrate, "get_compiled_graph", lambda: object())
    monkeypatch.setattr(orchestrate, "llm_is_configured", lambda: False)

    async def all_ready() -> list[dict[str, str]]:
        return [
            {"name": name, "status": "ready"}
            for name in ("forecast", "routing", "classification", "circularity")
        ]

    monkeypatch.setattr(orchestrate, "check_agent_health", all_ready)

    response = api_client.get("/v1/orchestrate/health")
    assert response.status_code == 200
    assert response.json()["status"] == "unavailable"
    assert response.json()["llm_configured"] is False
    assert "OPENAI_API_KEY" in response.json()["reason"]
    assert response.json()["model"] == orchestrate.settings.openai_model


def test_chat_timeout_protection(api_client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(orchestrate, "get_compiled_graph", lambda: FakeGraph(delay=0.1))
    monkeypatch.setattr(orchestrate, "ORCHESTRATION_TIMEOUT_SECONDS", 0.01)

    response = api_client.post(
        "/v1/orchestrate/chat",
        json={"message": "Prévois refuse pour Bronx_1 sur horizon 3."},
    )

    assert response.status_code == 200
    assert response.json()["errors"][0]["message"] == "Request timed out."


def test_conversation_id_generated(api_client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(orchestrate, "get_compiled_graph", lambda: FakeGraph())

    response = api_client.post(
        "/v1/orchestrate/chat",
        json={"message": "Bonjour."},
    )

    assert response.status_code == 200
    assert len(response.json()["conversation_id"]) == 36


def test_clear_conversation_returns_reset_marker(api_client: TestClient) -> None:
    response = api_client.post("/v1/orchestrate/clear")
    assert response.status_code == 200
    assert response.json() == {"status": "cleared", "conversation_id": ""}


def test_invalid_image_attachment_is_rejected(api_client: TestClient) -> None:
    response = api_client.post(
        "/v1/orchestrate/chat",
        json={"message": "Classe cette image.", "image_base64": "not-base64"},
    )
    assert response.status_code == 422
