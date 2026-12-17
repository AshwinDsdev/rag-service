from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import Any, TypeVar

from google import genai
from google.genai import errors, types
from pydantic import BaseModel

from src.schemas import LLMRequest, StructuredLLMResponse

DEFAULT_MODEL = "gemini-3.5-flash-lite"

T = TypeVar("T", bound=BaseModel)


class LLMError(Exception):
    """Base exception for LLM client errors."""


class LLMConfigError(LLMError):
    """Raised when required LLM configuration (e.g., API key) is missing or invalid."""


class LLMRequestError(LLMError):
    """Raised when an LLM API or network request fails."""

    def __init__(self, message: str, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


@dataclass(frozen=True, slots=True)
class LLMResponse:
    """Result of a single async text generation call."""

    text: str
    model: str
    prompt_tokens: int | None
    completion_tokens: int | None
    total_tokens: int | None
    latency_ms: float


class AsyncGeminiClient:
    """Reusable async Gemini client pooling a single `genai.Client` instance."""

    def __init__(
        self,
        api_key: str | None = None,
        default_model: str | None = None,
    ) -> None:
        resolved_key = (
            api_key if api_key is not None else os.getenv("GEMINI_API_KEY", "")
        ).strip()
        if not resolved_key:
            raise LLMConfigError("Missing GEMINI_API_KEY environment variable.")

        self._api_key = resolved_key
        self._default_model = (
            (default_model or os.getenv("GEMINI_MODEL", "")).strip() or DEFAULT_MODEL
        )
        self._client: genai.Client | None = None

    async def __aenter__(self) -> AsyncGeminiClient:
        if self._client is None:
            self._client = genai.Client(api_key=self._api_key)
        return self

    async def __aexit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        if self._client is not None:
            aclose = getattr(self._client.aio, "aclose", None)
            if callable(aclose):
                await aclose()
            self._client = None

    def _get_client(self) -> genai.Client:
        if self._client is None:
            raise LLMConfigError(
                "AsyncGeminiClient must be used within an 'async with' block."
            )
        return self._client

    async def generate_text(
        self,
        prompt: str,
        system_instruction: str | None = None,
        *,
        model: str | None = None,
    ) -> LLMResponse:
        """Send an async text generation request using the pooled Gemini client."""
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("Prompt must be a non-empty string.")

        client = self._get_client()
        target_model = (model or "").strip() or self._default_model
        config = (
            types.GenerateContentConfig(system_instruction=system_instruction)
            if system_instruction
            else None
        )

        start = time.perf_counter()
        try:
            response = await client.aio.models.generate_content(
                model=target_model,
                contents=prompt,
                config=config,
            )
        except errors.APIError as exc:
            raise LLMRequestError(
                f"Gemini API error ({exc.code}): {exc.message}",
                status_code=exc.code,
            ) from exc
        except Exception as exc:
            raise LLMRequestError(f"Gemini request failed: {exc}") from exc

        latency_ms = round((time.perf_counter() - start) * 1000, 2)
        usage = response.usage_metadata

        return LLMResponse(
            text=response.text or "",
            model=target_model,
            prompt_tokens=usage.prompt_token_count if usage else None,
            completion_tokens=usage.candidates_token_count if usage else None,
            total_tokens=usage.total_token_count if usage else None,
            latency_ms=latency_ms,
        )

    async def generate_structured(
        self,
        request: LLMRequest,
        response_schema: type[T],
    ) -> StructuredLLMResponse[T]:
        """Send an async structured generation request and validate JSON output."""
        client = self._get_client()
        target_model = (request.model or "").strip() or self._default_model

        config_kwargs: dict[str, Any] = {
            "temperature": request.temperature,
            "max_output_tokens": request.max_tokens,
            "response_mime_type": "application/json",
            "response_schema": response_schema,
        }
        if request.system_prompt is not None:
            config_kwargs["system_instruction"] = request.system_prompt
        if request.thinking_effort is not None:
            config_kwargs["thinking_config"] = types.ThinkingConfig(
                thinking_level=types.ThinkingLevel(request.thinking_effort.upper())
            )

        config = types.GenerateContentConfig(**config_kwargs)

        start = time.perf_counter()
        try:
            response = await client.aio.models.generate_content(
                model=target_model,
                contents=request.user_prompt,
                config=config,
            )
        except errors.APIError as exc:
            raise LLMRequestError(
                f"Gemini API error ({exc.code}): {exc.message}",
                status_code=exc.code,
            ) from exc
        except Exception as exc:
            raise LLMRequestError(f"Gemini request failed: {exc}") from exc

        latency_ms = round((time.perf_counter() - start) * 1000, 2)
        data = response_schema.model_validate_json(response.text or "")
        usage = response.usage_metadata

        return StructuredLLMResponse[T](
            data=data,
            model=target_model,
            prompt_tokens=usage.prompt_token_count if usage else None,
            completion_tokens=usage.candidates_token_count if usage else None,
            total_tokens=usage.total_token_count if usage else None,
            latency_ms=latency_ms,
        )
