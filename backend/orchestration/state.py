"""Typed LangGraph state shared by orchestration nodes."""

from __future__ import annotations

from typing import Any, TypedDict

from langchain_core.messages import BaseMessage


class AgentState(TypedDict, total=False):
    """Request-scoped orchestration state; conversation persistence is client-side."""

    messages: list[BaseMessage]
    message: str
    image_base64: str | None
    intent: str | None
    required_agents: list[str]
    tool_calls: list[dict[str, Any]]
    results: dict[str, Any]
    errors: list[dict[str, Any]]
    final_response: str | None
    needs_clarification: bool
    clarification_question: str | None
    tool_arguments: dict[str, dict[str, Any]]
    conversation_id: str
    agents_used: list[str]
    tokens_used: int
    completion_tokens_used: int
    estimated_cost_usd: float
    llm_error: str | None
