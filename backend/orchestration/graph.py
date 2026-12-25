"""LangGraph flow: receive → analyze → dispatch → execute → validate → synthesize.

```mermaid
flowchart LR
    receive --> analyze_intent
    analyze_intent -->|clarification or LLM unavailable| END
    analyze_intent -->|intent ready| route_to_agent
    route_to_agent --> execute_tools
    execute_tools --> validate_outputs
    validate_outputs --> synthesize_response
    synthesize_response --> END
```
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
from typing import Any, Literal

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langgraph.graph import END, StateGraph
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from backend.agents.classification.schemas import (
    ClassificationRequest,
    ClassificationResult,
)
from backend.agents.circularity.schemas import CircularityInput, CircularityReport
from backend.agents.routing.schemas import RoutingRequest, RoutingResponse
from backend.core.config import settings
from backend.orchestration.llm import (
    LLMClient,
    LLMResult,
    MAX_LLM_CALLS_PER_REQUEST,
    OpenAIChatClient,
    estimate_prompt_cost_upper_bound,
)
from backend.orchestration.prompts import (
    INTENT_CLASSIFIER_PROMPT,
    RESPONSE_FORMATTER_PROMPT,
    SYSTEM_PROMPT,
)
from backend.orchestration.state import AgentState
from backend.orchestration.tools import (
    ToolError,
    classify_image,
    compute_circularity,
    forecast_waste,
    optimize_routes,
)
from backend.schemas.agents import WasteForecastInput, WasteForecastOutput

logger = logging.getLogger(__name__)
AGENT_NAMES = ("forecast", "routing", "classification", "circularity")
MAX_INTENT_CONTEXT_CHARS = 12_000
MAX_RESULTS_CONTEXT_CHARS = 20_000
NUMBER_PATTERN = re.compile(r"(?<![\w])[-+]?\d+(?:[.,]\d+)?%?")


def _validate_explicit_values(value: Any, message: str) -> None:
    """Reject model-extracted scalar arguments that are not stated by the user."""
    if isinstance(value, dict):
        for nested in value.values():
            _validate_explicit_values(nested, message)
    elif isinstance(value, (list, tuple)):
        for nested in value:
            _validate_explicit_values(nested, message)
    elif isinstance(value, bool) or value is None:
        return
    elif isinstance(value, (int, float)):
        literal = str(value).replace(".", r"\.")
        if not re.search(rf"(?<![\w.]){literal}(?![\w.])", message):
            raise ValueError(f"Numeric argument {value!r} is not explicit in the user's message.")
    elif str(value).casefold() not in message.casefold():
        raise ValueError(f"Argument {value!r} is not explicit in the user's message.")


class PlannedToolCall(BaseModel):
    model_config = ConfigDict(extra="forbid")

    agent: Literal["forecast", "routing", "classification", "circularity"]
    arguments: dict[str, Any]


class IntentPlan(BaseModel):
    model_config = ConfigDict(extra="forbid")

    intent: Literal[
        "forecast", "routing", "classification", "circularity", "multi_agent", "chitchat"
    ]
    calls: list[PlannedToolCall] = Field(default_factory=list)
    needs_clarification: bool = False
    clarification_question: str | None = None


Tool = Any
DEFAULT_TOOLS: dict[str, Tool] = {
    "forecast": forecast_waste,
    "routing": optimize_routes,
    "classification": classify_image,
    "circularity": compute_circularity,
}


def _client_result(value: LLMResult | str) -> LLMResult:
    """Keep injectable test clients lightweight while normalizing token usage."""
    if isinstance(value, LLMResult):
        return value
    return LLMResult(content=value, tokens_used=0)


def _render_history(messages: list[BaseMessage]) -> str:
    lines: list[str] = []
    for item in messages[-12:]:
        role = "assistant" if isinstance(item, AIMessage) else "user"
        content = item.content if isinstance(item.content, str) else str(item.content)
        lines.append(f"{role}: {content[:2_000]}")
    return "\n".join(lines)[-MAX_INTENT_CONTEXT_CHARS:]


def _validate_call_arguments(
    call: PlannedToolCall,
    *,
    message: str,
    image_base64: str | None,
) -> dict[str, Any]:
    arguments = dict(call.arguments)
    if call.agent == "forecast":
        required = {"area_id", "waste_type", "horizon"}
        if not required.issubset(arguments):
            raise ValueError("Forecast requires area_id, waste_type, and horizon explicitly.")
        if str(arguments["area_id"]).casefold() not in message.casefold():
            raise ValueError("Forecast area_id must be present in the user's message.")
        if str(arguments["waste_type"]).casefold() not in message.casefold():
            raise ValueError("Forecast waste_type must be present in the user's message.")
        if str(arguments["horizon"]) not in message:
            raise ValueError("Forecast horizon must be present in the user's message.")
        return WasteForecastInput.model_validate(arguments).model_dump(mode="json")
    if call.agent == "routing":
        required = {"depot", "points", "vehicles", "data_source"}
        if not required.issubset(arguments):
            raise ValueError("Routing requires a complete depot, points, vehicles, and data_source.")
        _validate_explicit_values(arguments, message)
        return RoutingRequest.model_validate(arguments).model_dump(mode="json")
    if call.agent == "classification":
        arguments["image_base64"] = image_base64 or arguments.get("image_base64")
        if not arguments.get("image_base64"):
            raise ValueError("Classification requires an image_base64 attachment.")
        validated = ClassificationRequest.model_validate(
            {"image_base64": arguments["image_base64"]}
        )
        return {"image_base64": validated.image_base64}
    if call.agent == "circularity":
        if not {"period", "flows_kg"}.issubset(arguments):
            raise ValueError("Circularity requires period and flows_kg explicitly.")
        if any(flow.casefold() not in message.casefold() for flow in arguments["flows_kg"]):
            raise ValueError("Every circularity flow key must be explicit in the user's message.")
        _validate_explicit_values(arguments, message)
        return CircularityInput.model_validate(arguments).model_dump(mode="json")
    raise ValueError(f"Unsupported agent: {call.agent}")


def _fallback_response(state: AgentState) -> str:
    if state.get("needs_clarification"):
        return state.get("clarification_question") or "Pouvez-vous préciser votre demande ?"
    if state.get("llm_error"):
        return (
            "L'orchestrateur LLM est indisponible pour le moment. "
            "Aucun calcul n'a été effectué."
        )
    results = state.get("results", {})
    errors = state.get("errors", [])
    if not results and not errors:
        return "Bonjour. Je peux vous aider avec les prévisions, les tournées, la classification ou la circularité."
    payload = json.dumps(
        {"results": results, "errors": errors},
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return f"Résultats structurés des agents EcoAgent : {payload}"


def _source_numbers(results: dict[str, Any]) -> set[str]:
    source = json.dumps(results, ensure_ascii=False, default=str)
    allowed = set(NUMBER_PATTERN.findall(source))
    for match in NUMBER_PATTERN.findall(source):
        raw = match.rstrip("%").replace(",", ".")
        try:
            value = float(raw)
        except ValueError:
            continue
        if 0 <= value <= 1:
            allowed.add(f"{value * 100:g}%")
    return allowed


def _contains_unreported_number(response: str, results: dict[str, Any]) -> bool:
    allowed = _source_numbers(results)
    return any(number not in allowed for number in NUMBER_PATTERN.findall(response))


def build_graph(
    *,
    llm_client: LLMClient | None = None,
    tools: dict[str, Tool] | None = None,
):
    """Build a request-stateless graph; inject mock LLM/tools for deterministic tests."""
    active_tools = {**DEFAULT_TOOLS, **(tools or {})}

    async def receive(state: AgentState) -> AgentState:
        messages = list(state.get("messages", []))
        if not messages or not isinstance(messages[-1], HumanMessage):
            messages.append(HumanMessage(content=state.get("message", "")))
        return {
            "messages": messages,
            "results": {},
            "errors": [],
            "tool_calls": [],
            "agents_used": [],
            "tokens_used": 0,
            "completion_tokens_used": 0,
            "estimated_cost_usd": 0.0,
            "needs_clarification": False,
        }

    async def analyze_intent(state: AgentState) -> AgentState:
        client = llm_client
        result: LLMResult | None = None
        try:
            if client is None:
                client = OpenAIChatClient()
            message = state.get("message", "")
            history = _render_history(state.get("messages", []))
            user_prompt = (
                f"Historique et message :\n{history}\n"
                f"<user_message>{message[:MAX_INTENT_CONTEXT_CHARS]}</user_message>\n"
                f"Image jointe : {'oui' if state.get('image_base64') else 'non'}"
            )
            call_token_limit = max(
                1,
                (
                    settings.openai_max_tokens_per_request
                    + MAX_LLM_CALLS_PER_REQUEST
                    - 1
                )
                // MAX_LLM_CALLS_PER_REQUEST,
            )
            projected_cost = estimate_prompt_cost_upper_bound(
                INTENT_CLASSIFIER_PROMPT, user_prompt, call_token_limit
            )
            if projected_cost > settings.max_cost_per_request:
                raise RuntimeError("The estimated LLM call cost exceeds MAX_COST_PER_REQUEST.")
            result = _client_result(
                await client.complete(
                    INTENT_CLASSIFIER_PROMPT,
                    user_prompt,
                    max_completion_tokens=call_token_limit,
                )
            )
            if result.estimated_cost_usd > settings.max_cost_per_request:
                raise RuntimeError("The measured LLM call cost exceeds MAX_COST_PER_REQUEST.")
            plan = IntentPlan.model_validate_json(result.content)
            if plan.needs_clarification:
                question = plan.clarification_question or "Pouvez-vous fournir les paramètres manquants ?"
                return {
                    "intent": plan.intent,
                    "required_agents": [],
                    "needs_clarification": True,
                    "clarification_question": question,
                    "final_response": question,
                    "tokens_used": result.tokens_used,
                    "completion_tokens_used": result.completion_tokens,
                    "estimated_cost_usd": result.estimated_cost_usd,
                }
            if plan.intent == "chitchat":
                if plan.calls:
                    raise ValueError("Chitchat intent cannot dispatch domain tools.")
            elif not plan.calls:
                raise ValueError("Quantitative intent must dispatch at least one domain tool.")
            if plan.intent == "multi_agent" and len(plan.calls) < 2:
                raise ValueError("multi_agent intent requires at least two tool calls.")
            if plan.intent != "multi_agent" and len(plan.calls) > 1:
                raise ValueError("Multiple tools require the multi_agent intent.")
            if plan.intent in AGENT_NAMES and any(
                call.agent != plan.intent for call in plan.calls
            ):
                raise ValueError("The selected tool does not match the detected intent.")
            if len({call.agent for call in plan.calls}) != len(plan.calls):
                raise ValueError("A single request cannot dispatch the same agent twice.")

            validated_calls = []
            try:
                for call in plan.calls:
                    args = _validate_call_arguments(
                        call,
                        message=message,
                        image_base64=state.get("image_base64"),
                    )
                    validated_calls.append({"agent": call.agent, "arguments": args})
            except (ValidationError, ValueError) as exc:
                question = (
                    "Il manque des paramètres requis ou ils sont invalides. "
                    "Pouvez-vous les préciser avant que je lance le calcul ?"
                )
                return {
                    "intent": plan.intent,
                    "required_agents": [],
                    "needs_clarification": True,
                    "clarification_question": question,
                    "final_response": question,
                    "errors": [{"stage": "validate_tool_arguments", "message": str(exc)}],
                    "tokens_used": result.tokens_used,
                    "completion_tokens_used": result.completion_tokens,
                    "estimated_cost_usd": result.estimated_cost_usd,
                }
            return {
                "intent": plan.intent,
                "required_agents": [call["agent"] for call in validated_calls],
                "tool_arguments": {
                    call["agent"]: call["arguments"] for call in validated_calls
                },
                "tokens_used": result.tokens_used,
                "completion_tokens_used": result.completion_tokens,
                "estimated_cost_usd": result.estimated_cost_usd,
            }
        except Exception as exc:
            logger.warning("orchestration_intent_analysis_failed", extra={"error": str(exc)})
            return {
                "intent": None,
                "required_agents": [],
                "needs_clarification": False,
                "llm_error": str(exc),
                "errors": [{"stage": "analyze_intent", "message": str(exc)}],
                "final_response": (
                    "Je n'ai pas pu analyser la demande. Vérifiez les paramètres "
                    "ou réessayez plus tard."
                ),
                "tokens_used": result.tokens_used if result else 0,
                "completion_tokens_used": result.completion_tokens if result else 0,
                "estimated_cost_usd": result.estimated_cost_usd if result else 0.0,
            }

    async def route_to_agent(state: AgentState) -> AgentState:
        arguments = state.get("tool_arguments", {})
        calls = [
            {"agent": agent, "arguments": arguments[agent]}
            for agent in state.get("required_agents", [])
        ]
        return {"tool_calls": calls, "agents_used": [call["agent"] for call in calls]}

    async def execute_tools(state: AgentState) -> AgentState:
        calls = state.get("tool_calls", [])

        async def execute(call: dict[str, Any]) -> tuple[str, Any, dict[str, Any] | None]:
            agent = call["agent"]
            try:
                if agent == "routing":
                    result = await active_tools[agent](
                        RoutingRequest.model_validate(call["arguments"])
                    )
                else:
                    result = await active_tools[agent](**call["arguments"])
                return agent, result, None
            except Exception as exc:
                if isinstance(exc, ToolError):
                    message = str(exc)
                    status_code = exc.status_code
                else:
                    message = f"{agent} tool call failed."
                    status_code = None
                logger.warning(
                    "orchestration_tool_failed",
                    extra={"tool_name": agent, "error": message, "status_code": status_code},
                )
                return agent, None, {
                    "stage": "execute_tools",
                    "agent": agent,
                    "message": message,
                    "status_code": status_code,
                }

        outcomes = await asyncio.gather(*(execute(call) for call in calls))
        results = {
            agent: result for agent, result, error in outcomes if error is None
        }
        errors = [error for _, _, error in outcomes if error is not None]
        return {"results": results, "errors": errors}

    async def validate_outputs(state: AgentState) -> AgentState:
        schemas: dict[str, type[BaseModel]] = {
            "forecast": WasteForecastOutput,
            "routing": RoutingResponse,
            "classification": ClassificationResult,
            "circularity": CircularityReport,
        }
        valid_results: dict[str, Any] = {}
        errors = list(state.get("errors", []))
        for agent, output in state.get("results", {}).items():
            try:
                valid_results[agent] = schemas[agent].model_validate(output).model_dump(
                    mode="json"
                )
            except (ValidationError, TypeError, ValueError) as exc:
                errors.append(
                    {
                        "stage": "validate_outputs",
                        "agent": agent,
                        "message": f"{agent} returned data that does not match its response schema.",
                    }
                )
                logger.error(
                    "orchestration_output_schema_invalid",
                    extra={"agent": agent, "error": str(exc)},
                )
        return {"results": valid_results, "errors": errors}

    async def synthesize_response(state: AgentState) -> AgentState:
        if state.get("needs_clarification") or state.get("llm_error"):
            return {"final_response": state.get("final_response") or _fallback_response(state)}
        if state.get("intent") == "chitchat":
            return {
                "final_response": (
                    "Bonjour ! Je peux vous aider avec les prévisions de déchets, "
                    "l'optimisation des tournées, la classification d'images et "
                    "l'évaluation de circularité."
                )
            }
        results = state.get("results", {})
        if not results:
            return {"final_response": _fallback_response(state)}

        client = llm_client
        result: LLMResult | None = None
        try:
            if client is None:
                client = OpenAIChatClient()
            context = json.dumps(
                {"agents_used": state.get("agents_used", []), "results": results,
                 "errors": state.get("errors", [])},
                ensure_ascii=False,
                separators=(",", ":"),
            )[:MAX_RESULTS_CONTEXT_CHARS]
            remaining_completion_tokens = (
                settings.openai_max_tokens_per_request
                - state.get("completion_tokens_used", 0)
            )
            call_token_limit = min(
                remaining_completion_tokens,
                max(
                    1,
                    (
                        settings.openai_max_tokens_per_request
                        + MAX_LLM_CALLS_PER_REQUEST
                        - 1
                    )
                    // MAX_LLM_CALLS_PER_REQUEST,
                ),
            )
            if call_token_limit < 1:
                raise RuntimeError("The request completion-token budget is exhausted.")
            system_prompt = f"{SYSTEM_PROMPT}\n{RESPONSE_FORMATTER_PROMPT}"
            user_prompt = f"Résultats vérifiés des agents :\n{context}"
            projected_cost = estimate_prompt_cost_upper_bound(
                system_prompt, user_prompt, call_token_limit
            )
            if state.get("estimated_cost_usd", 0.0) + projected_cost > settings.max_cost_per_request:
                raise RuntimeError("The estimated request cost exceeds MAX_COST_PER_REQUEST.")
            result = _client_result(
                await client.complete(
                    system_prompt,
                    user_prompt,
                    max_completion_tokens=call_token_limit,
                )
            )
            total_cost = state.get("estimated_cost_usd", 0.0) + result.estimated_cost_usd
            if total_cost > settings.max_cost_per_request:
                raise RuntimeError("The measured request cost exceeds MAX_COST_PER_REQUEST.")
            response = result.content.strip()
            if not response or _contains_unreported_number(response, results):
                logger.warning("orchestration_response_rejected_unreported_number")
                response = _fallback_response(state)
            return {
                "final_response": response,
                "tokens_used": state.get("tokens_used", 0) + result.tokens_used,
                "completion_tokens_used": (
                    state.get("completion_tokens_used", 0) + result.completion_tokens
                ),
                "estimated_cost_usd": total_cost,
            }
        except Exception as exc:
            logger.warning("orchestration_synthesis_failed", extra={"error": str(exc)})
            return {
                "final_response": _fallback_response(state),
                "errors": [
                    *state.get("errors", []),
                    {"stage": "synthesize_response", "message": "LLM response synthesis failed."},
                ],
                "tokens_used": state.get("tokens_used", 0)
                + (result.tokens_used if result else 0),
                "completion_tokens_used": state.get("completion_tokens_used", 0)
                + (result.completion_tokens if result else 0),
                "estimated_cost_usd": state.get("estimated_cost_usd", 0.0)
                + (result.estimated_cost_usd if result else 0.0),
            }

    graph = StateGraph(AgentState)
    graph.add_node("receive", receive)
    graph.add_node("analyze_intent", analyze_intent)
    graph.add_node("route_to_agent", route_to_agent)
    graph.add_node("execute_tools", execute_tools)
    graph.add_node("validate_outputs", validate_outputs)
    graph.add_node("synthesize_response", synthesize_response)
    graph.set_entry_point("receive")
    graph.add_edge("receive", "analyze_intent")
    graph.add_conditional_edges(
        "analyze_intent",
        lambda state: (
            END
            if state.get("needs_clarification") or state.get("llm_error")
            else "route_to_agent"
        ),
        {"route_to_agent": "route_to_agent", END: END},
    )
    graph.add_edge("route_to_agent", "execute_tools")
    graph.add_edge("execute_tools", "validate_outputs")
    graph.add_edge("validate_outputs", "synthesize_response")
    graph.add_edge("synthesize_response", END)
    return graph.compile()


_compiled_graph = None


def get_compiled_graph():
    """Return the process-wide compiled graph; request data is never checkpointed."""
    global _compiled_graph
    if _compiled_graph is None:
        _compiled_graph = build_graph()
    return _compiled_graph
