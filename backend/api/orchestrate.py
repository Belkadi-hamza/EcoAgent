"""Stateless chat endpoint for the LangGraph multi-agent orchestrator."""

from __future__ import annotations

import asyncio
import logging
import time
import uuid
from typing import Any
from typing import Literal

from fastapi import APIRouter, Request
from pydantic import BaseModel, ConfigDict, Field, field_validator
from langchain_core.messages import AIMessage, HumanMessage

from backend.agents.classification.schemas import ClassificationRequest
from backend.core.config import settings
from backend.orchestration.graph import get_compiled_graph
from backend.orchestration.llm import llm_is_configured
from backend.orchestration.tools import check_agent_health

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/v1/orchestrate", tags=["orchestration"])
ORCHESTRATION_TIMEOUT_SECONDS = 30.0
MAX_HISTORY_MESSAGES = 20
MAX_HISTORY_MESSAGE_CHARS = 2_000


class ConversationMessage(BaseModel):
    model_config = ConfigDict(extra="forbid")

    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=MAX_HISTORY_MESSAGE_CHARS)


class OrchestrationChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    message: str = Field(min_length=1, max_length=8_000)
    conversation_id: str | None = None
    history: list[ConversationMessage] = Field(default_factory=list, max_length=MAX_HISTORY_MESSAGES)
    image_base64: str | None = None

    @field_validator("image_base64")
    @classmethod
    def validate_optional_image(cls, image: str | None) -> str | None:
        if image is not None:
            ClassificationRequest(image_base64=image)
        return image


class OrchestrationChatResponse(BaseModel):
    response: str
    agents_used: list[str]
    results: dict[str, Any]
    conversation_id: str
    intent: str | None = None
    needs_clarification: bool = False
    errors: list[dict[str, Any]] = Field(default_factory=list)
    tokens_used: int = 0
    estimated_cost_usd: float = 0.0


@router.post("/chat", response_model=OrchestrationChatResponse)
async def chat(
    payload: OrchestrationChatRequest,
    http_request: Request,
) -> OrchestrationChatResponse:
    """Run a bounded request through intent analysis, domain tools, and synthesis."""
    conversation_id = payload.conversation_id or str(uuid.uuid4())
    request_id = http_request.headers.get("X-Request-ID") or str(uuid.uuid4())
    messages = [
        HumanMessage(content=item.content)
        if item.role == "user"
        else AIMessage(content=item.content)
        for item in payload.history
    ]
    messages.append(HumanMessage(content=payload.message))
    started = time.perf_counter()
    try:
        result = await asyncio.wait_for(
            get_compiled_graph().ainvoke(
                {
                    "message": payload.message,
                    "messages": messages,
                    "image_base64": payload.image_base64,
                    "conversation_id": conversation_id,
                }
            ),
            timeout=ORCHESTRATION_TIMEOUT_SECONDS,
        )
    except asyncio.TimeoutError:
        logger.error(
            "orchestration_request_timeout",
            extra={"request_id": request_id, "conversation_id": conversation_id},
        )
        return OrchestrationChatResponse(
            response="La demande a dépassé le délai maximal. Aucun résultat incomplet n'est présenté.",
            agents_used=[],
            results={},
            conversation_id=conversation_id,
            errors=[{"stage": "orchestration", "message": "Request timed out."}],
        )
    except Exception:
        logger.exception(
            "orchestration_request_failed",
            extra={"request_id": request_id, "conversation_id": conversation_id},
        )
        return OrchestrationChatResponse(
            response="L'orchestrateur n'a pas pu traiter la demande. Veuillez réessayer.",
            agents_used=[],
            results={},
            conversation_id=conversation_id,
            errors=[{"stage": "orchestration", "message": "Unexpected orchestration failure."}],
        )

    latency_ms = round((time.perf_counter() - started) * 1000, 3)
    response = OrchestrationChatResponse(
        response=result.get("final_response") or "Aucune réponse n'a été produite.",
        agents_used=result.get("agents_used", []),
        results=result.get("results", {}),
        conversation_id=conversation_id,
        intent=result.get("intent"),
        needs_clarification=result.get("needs_clarification", False),
        errors=result.get("errors", []),
        tokens_used=result.get("tokens_used", 0),
        estimated_cost_usd=result.get("estimated_cost_usd", 0.0),
    )
    logger.info(
        "orchestration_chat_completed",
        extra={
            "request_id": request_id,
            "conversation_id": conversation_id,
            "message_length": len(payload.message),
            "intent": response.intent,
            "agents_used": response.agents_used,
            "latency_ms": latency_ms,
            "tokens_used": response.tokens_used,
            "estimated_cost_usd": response.estimated_cost_usd,
        },
    )
    return response


@router.get("/health")
async def orchestration_health() -> dict[str, object]:
    """Report LLM, graph, and individual domain-agent availability."""
    try:
        compiled = get_compiled_graph()
        graph_ready = compiled is not None
    except Exception:
        logger.exception("orchestration_graph_unavailable")
        graph_ready = False
    agents = await check_agent_health()
    ready = (
        llm_is_configured()
        and graph_ready
        and all(agent["status"] == "ready" for agent in agents)
    )
    if not llm_is_configured():
        reason = "LLM_API_KEY/OPENAI_API_KEY is missing or the configured LLM provider is unsupported."
    elif not graph_ready:
        reason = "The orchestration graph is unavailable."
    else:
        unavailable_agents = [
            agent["name"] for agent in agents if agent["status"] != "ready"
        ]
        reason = (
            f"Agent health checks unavailable: {', '.join(unavailable_agents)}."
            if unavailable_agents
            else None
        )
    return {
        "status": "ready" if ready else "unavailable",
        "reason": reason,
        "llm_provider": settings.llm_provider,
        "model": settings.llm_model or settings.openai_model,
        "llm_configured": llm_is_configured(),
        "graph_compiled": graph_ready,
        "agents": agents,
    }


@router.post("/clear")
async def clear_conversation() -> dict[str, str]:
    """Return the client-side conversation reset marker; no server memory is retained."""
    return {"status": "cleared", "conversation_id": ""}
