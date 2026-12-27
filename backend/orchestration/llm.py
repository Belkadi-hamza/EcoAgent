"""Small asynchronous OpenAI adapter with an explicit per-call output-token cap."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from openai import AsyncOpenAI

from backend.core.config import settings

MAX_LLM_CALLS_PER_REQUEST = 2


@dataclass(frozen=True)
class LLMResult:
    content: str
    tokens_used: int
    prompt_tokens: int = 0
    completion_tokens: int = 0
    estimated_cost_usd: float = 0.0
    model: str | None = None


class LLMClient(Protocol):
    async def complete(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        max_completion_tokens: int,
    ) -> LLMResult: ...


def estimate_prompt_cost_upper_bound(
    system_prompt: str,
    user_prompt: str,
    max_completion_tokens: int,
) -> float:
    """Conservatively estimate one call using UTF-8 bytes as an input-token ceiling."""
    prompt_token_ceiling = len(system_prompt.encode("utf-8")) + len(
        user_prompt.encode("utf-8")
    ) + 64
    input_rate = (
        0.0
        if settings.llm_provider == "groq"
        else settings.openai_input_cost_per_million_tokens
    )
    output_rate = (
        0.0
        if settings.llm_provider == "groq"
        else settings.openai_output_cost_per_million_tokens
    )
    return (
        prompt_token_ceiling * input_rate
        + max_completion_tokens * output_rate
    ) / 1_000_000


class OpenAIChatClient:
    """Runtime provider; absent configuration is reported instead of mocked silently."""

    def __init__(self) -> None:
        if settings.llm_provider not in {"openai", "groq"}:
            raise RuntimeError(f"Unsupported LLM provider: {settings.llm_provider}")
        api_key = settings.llm_api_key or settings.openai_api_key
        if not api_key:
            raise RuntimeError("LLM_API_KEY or OPENAI_API_KEY is not configured.")
        base_url = settings.llm_base_url or (
            "https://api.openai.com/v1"
            if settings.llm_provider == "openai"
            else "https://api.groq.com/openai/v1"
        )
        self._client = AsyncOpenAI(
            api_key=api_key,
            base_url=base_url,
            timeout=15.0,
            max_retries=0,
        )
        self._model = (
            settings.llm_model
            or settings.openai_model
            or ("gpt-4o-mini" if settings.llm_provider == "openai" else "llama-3.1-8b-instant")
        )

    async def complete(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        max_completion_tokens: int,
    ) -> LLMResult:
        if not 1 <= max_completion_tokens <= settings.openai_max_tokens_per_request:
            raise ValueError("Completion token allowance is outside the configured request budget.")
        projected_cost = estimate_prompt_cost_upper_bound(
            system_prompt, user_prompt, max_completion_tokens
        )
        if projected_cost > settings.max_cost_per_request:
            raise RuntimeError("The estimated LLM call cost exceeds MAX_COST_PER_REQUEST.")
        response = await self._client.chat.completions.create(
            model=self._model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0,
            max_tokens=max_completion_tokens,
        )
        content = response.choices[0].message.content
        if content is None:
            raise RuntimeError("LLM returned an empty completion.")
        usage = response.usage
        prompt_tokens = usage.prompt_tokens if usage else 0
        completion_tokens = usage.completion_tokens if usage else 0
        estimated_cost_usd = (
            prompt_tokens * settings.openai_input_cost_per_million_tokens
            + completion_tokens * settings.openai_output_cost_per_million_tokens
        ) / 1_000_000
        if estimated_cost_usd > settings.max_cost_per_request:
            raise RuntimeError("The measured LLM call cost exceeds MAX_COST_PER_REQUEST.")
        return LLMResult(
            content=content,
            tokens_used=usage.total_tokens if usage else 0,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            estimated_cost_usd=estimated_cost_usd,
            model=response.model,
        )


def llm_is_configured() -> bool:
    return (
        settings.llm_provider in {"openai", "groq"}
        and bool(settings.llm_api_key or settings.openai_api_key)
    )
