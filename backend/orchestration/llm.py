"""Small asynchronous OpenAI adapter with an explicit per-call output-token cap."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from openai import AsyncOpenAI

from backend.core.config import settings

MAX_COMPLETION_TOKENS_PER_CALL = 400
MAX_LLM_CALLS_PER_REQUEST = 2


@dataclass(frozen=True)
class LLMResult:
    content: str
    tokens_used: int


class LLMClient(Protocol):
    async def complete(self, system_prompt: str, user_prompt: str) -> LLMResult: ...


class OpenAIChatClient:
    """Runtime provider; absent configuration is reported instead of mocked silently."""

    def __init__(self) -> None:
        if settings.llm_provider != "openai":
            raise RuntimeError(f"Unsupported LLM provider: {settings.llm_provider}")
        if not settings.openai_api_key:
            raise RuntimeError("OPENAI_API_KEY is not configured.")
        self._client = AsyncOpenAI(
            api_key=settings.openai_api_key,
            timeout=15.0,
            max_retries=0,
        )

    async def complete(self, system_prompt: str, user_prompt: str) -> LLMResult:
        response = await self._client.chat.completions.create(
            model=settings.openai_model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0,
            max_tokens=MAX_COMPLETION_TOKENS_PER_CALL,
        )
        content = response.choices[0].message.content
        if content is None:
            raise RuntimeError("LLM returned an empty completion.")
        usage = response.usage
        return LLMResult(
            content=content,
            tokens_used=usage.total_tokens if usage else 0,
        )


def llm_is_configured() -> bool:
    return settings.llm_provider == "openai" and bool(settings.openai_api_key)
