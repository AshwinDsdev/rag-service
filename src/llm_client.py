from __future__ import annotations

import asyncio
import logging
import os
import random
import time
from dataclasses import dataclass
from typing import Any, TypeVar

import httpx
from google import genai
from google.genai import errors, types
from pydantic import BaseModel, ValidationError

from src.schemas import LLMRequest, StructuredLLMResponse

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "gemini-3.5-flash-lite"
DEFAULT_MISTRAL_MODEL = "mistral-small-latest"
MISTRAL_CHAT_COMPLETIONS_URL = "https://api.mistral.ai/v1/chat/completions"

RETRYABLE_STATUS_CODES = frozenset({408, 429, 500, 502, 503, 504})
FAIL_FAST_STATUS_CODES = frozenset({400, 401, 403, 404})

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
class _TokenUsage:
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None


@dataclass(frozen=True, slots=True)
class LLMResponse:
    """Result of a single async text generation call."""

    text: str
    model: str
    prompt_tokens: int | None
    completion_tokens: int | None
    total_tokens: int | None
    latency_ms: float


def _is_retryable_status(status_code: int | None) -> bool:
    if status_code is None:
        return False
    if status_code in FAIL_FAST_STATUS_CODES:
        return False
    return status_code in RETRYABLE_STATUS_CODES or 500 <= status_code < 600


class AsyncGeminiClient:
    """Reusable async LLM client pooling `genai.Client` and optional `httpx.AsyncClient`."""

    def __init__(
        self,
        api_key: str | None = None,
        default_model: str | None = None,
        *,
        fallback_model: str | None = None,
        mistral_api_key: str | None = None,
        mistral_model: str | None = None,
        timeout_seconds: float = 20.0,
        max_attempts: int = 3,
        max_total_attempts: int = 5,
        base_delay: float = 0.3,
        max_delay: float = 10.0,
    ) -> None:
        resolved_key = (
            api_key if api_key is not None else os.getenv("GEMINI_API_KEY", "")
        ).strip()
        if not resolved_key:
            raise LLMConfigError("Missing GEMINI_API_KEY environment variable.")

        if timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive.")
        if max_attempts < 1:
            raise ValueError("max_attempts must be at least 1.")
        if max_total_attempts < 1:
            raise ValueError("max_total_attempts must be at least 1.")
        if base_delay < 0 or max_delay < 0:
            raise ValueError("base_delay and max_delay must be non-negative.")

        self._api_key = resolved_key
        self._default_model = (
            (default_model or os.getenv("GEMINI_MODEL", "")).strip() or DEFAULT_MODEL
        )
        raw_fallback = (
            fallback_model
            if fallback_model is not None
            else os.getenv("GEMINI_FALLBACK_MODEL", "")
        )
        self._fallback_model: str | None = raw_fallback.strip() or None

        raw_mistral_key = (
            mistral_api_key
            if mistral_api_key is not None
            else os.getenv("MISTRAL_API_KEY", "")
        )
        self._mistral_api_key: str | None = raw_mistral_key.strip() or None

        raw_mistral_model = (
            mistral_model
            if mistral_model is not None
            else os.getenv("MISTRAL_MODEL", "")
        )
        self._mistral_model = raw_mistral_model.strip() or DEFAULT_MISTRAL_MODEL

        self._timeout_seconds = timeout_seconds
        self._max_attempts = max_attempts
        self._max_total_attempts = max_total_attempts
        self._base_delay = base_delay
        self._max_delay = max_delay

        self._client: genai.Client | None = None
        self._http_client: httpx.AsyncClient | None = None

    async def __aenter__(self) -> AsyncGeminiClient:
        if self._client is None:
            self._client = genai.Client(
                api_key=self._api_key,
                http_options=types.HttpOptions(
                    retry_options=types.HttpRetryOptions(attempts=1)
                ),
            )
        if self._mistral_api_key and self._http_client is None:
            self._http_client = httpx.AsyncClient(timeout=self._timeout_seconds)
        return self

    async def __aexit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        try:
            if self._client is not None:
                client = self._client
                self._client = None
                aclose = getattr(client.aio, "aclose", None)
                if callable(aclose):
                    await aclose()
        finally:
            if self._http_client is not None:
                http_client = self._http_client
                self._http_client = None
                await http_client.aclose()

    def _get_client(self) -> genai.Client:
        if self._client is None:
            raise LLMConfigError(
                "AsyncGeminiClient must be used within an 'async with' block."
            )
        return self._client

    def _get_http_client(self) -> httpx.AsyncClient:
        if self._http_client is None:
            raise LLMConfigError(
                "Mistral HTTP client is not initialized; ensure MISTRAL_API_KEY is set "
                "and AsyncGeminiClient is used within an 'async with' block."
            )
        return self._http_client

    def _build_routing_chain(self, primary_model: str) -> list[tuple[str, str]]:
        candidates: list[tuple[str, str | None]] = [
            ("gemini", primary_model),
            ("gemini", self._fallback_model),
            ("mistral", self._mistral_model if self._mistral_api_key else None),
        ]
        targets: list[tuple[str, str]] = []
        for provider, model in candidates:
            cleaned = (model or "").strip()
            if not cleaned:
                continue
            target = (provider, cleaned)
            if target not in targets:
                targets.append(target)
        return targets

    def _compute_backoff_delay(self, attempt: int) -> float:
        cap = min(self._max_delay, self._base_delay * (2**attempt))
        return random.uniform(0.0, cap)

    async def _call_gemini(
        self,
        model: str,
        prompt: str,
        *,
        system_instruction: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        thinking_effort: str | None = None,
        response_schema: type[BaseModel] | None = None,
    ) -> tuple[str, _TokenUsage]:
        client = self._get_client()

        config_kwargs: dict[str, Any] = {}
        if system_instruction is not None:
            config_kwargs["system_instruction"] = system_instruction
        if temperature is not None:
            config_kwargs["temperature"] = temperature
        if max_tokens is not None:
            config_kwargs["max_output_tokens"] = max_tokens
        if thinking_effort is not None:
            config_kwargs["thinking_config"] = types.ThinkingConfig(
                thinking_level=types.ThinkingLevel(thinking_effort.upper())
            )
        if response_schema is not None:
            config_kwargs["response_mime_type"] = "application/json"
            config_kwargs["response_schema"] = response_schema

        config = types.GenerateContentConfig(**config_kwargs) if config_kwargs else None
        response = await asyncio.wait_for(
            client.aio.models.generate_content(
                model=model,
                contents=prompt,
                config=config,
            ),
            timeout=self._timeout_seconds,
        )
        usage_meta = response.usage_metadata
        usage = _TokenUsage(
            prompt_tokens=usage_meta.prompt_token_count if usage_meta else None,
            completion_tokens=usage_meta.candidates_token_count if usage_meta else None,
            total_tokens=usage_meta.total_token_count if usage_meta else None,
        )
        return response.text or "", usage

    async def _call_mistral(
        self,
        model: str,
        prompt: str,
        *,
        system_instruction: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        response_schema: type[BaseModel] | None = None,
    ) -> tuple[str, _TokenUsage]:
        http_client = self._get_http_client()

        messages: list[dict[str, str]] = []
        if system_instruction:
            messages.append({"role": "system", "content": system_instruction})
        messages.append({"role": "user", "content": prompt})

        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
        }
        if temperature is not None:
            payload["temperature"] = temperature
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens
        if response_schema is not None:
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": response_schema.__name__,
                    "schema": response_schema.model_json_schema(),
                },
            }

        response = await asyncio.wait_for(
            http_client.post(
                MISTRAL_CHAT_COMPLETIONS_URL,
                headers={"Authorization": f"Bearer {self._mistral_api_key}"},
                json=payload,
            ),
            timeout=self._timeout_seconds,
        )
        response.raise_for_status()

        body = response.json()
        choices = body.get("choices") or []
        message = choices[0].get("message", {}) if choices else {}
        content = message.get("content")
        raw_text = content if isinstance(content, str) else ""

        usage_data = body.get("usage") or {}
        usage = _TokenUsage(
            prompt_tokens=usage_data.get("prompt_tokens"),
            completion_tokens=usage_data.get("completion_tokens"),
            total_tokens=usage_data.get("total_tokens"),
        )
        return raw_text, usage

    async def _call_with_resilience(
        self,
        *,
        prompt: str,
        primary_model: str,
        system_instruction: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        thinking_effort: str | None = None,
        response_schema: type[BaseModel] | None = None,
    ) -> tuple[str, _TokenUsage, str, float]:
        targets = self._build_routing_chain(primary_model)
        start = time.perf_counter()
        total_attempts = 0
        last_error: LLMRequestError | None = None

        for target_idx, (provider, model) in enumerate(targets):
            if total_attempts >= self._max_total_attempts:
                break

            remaining_targets = len(targets) - target_idx - 1
            target_budget = min(
                self._max_attempts,
                max(1, self._max_total_attempts - total_attempts - remaining_targets),
            )

            for attempt in range(target_budget):
                total_attempts += 1
                try:
                    if provider == "gemini":
                        raw_text, usage = await self._call_gemini(
                            model,
                            prompt,
                            system_instruction=system_instruction,
                            temperature=temperature,
                            max_tokens=max_tokens,
                            thinking_effort=thinking_effort,
                            response_schema=response_schema,
                        )
                    else:
                        raw_text, usage = await self._call_mistral(
                            model,
                            prompt,
                            system_instruction=system_instruction,
                            temperature=temperature,
                            max_tokens=max_tokens,
                            response_schema=response_schema,
                        )
                    latency_ms = round((time.perf_counter() - start) * 1000, 2)
                    return raw_text, usage, model, latency_ms
                except (LLMConfigError, ValueError, ValidationError):
                    raise
                except errors.APIError as exc:
                    err = LLMRequestError(
                        f"Gemini API error ({exc.code}): {exc.message}",
                        status_code=exc.code,
                    )
                    if not _is_retryable_status(exc.code):
                        raise err from exc
                    err.__cause__ = exc
                    last_error = err
                except httpx.HTTPStatusError as exc:
                    status_code = exc.response.status_code
                    err = LLMRequestError(
                        f"Mistral API error ({status_code}): {exc}",
                        status_code=status_code,
                    )
                    if not _is_retryable_status(status_code):
                        raise err from exc
                    err.__cause__ = exc
                    last_error = err
                except asyncio.TimeoutError as exc:
                    last_error = LLMRequestError(
                        f"{provider} ({model}) timed out after {self._timeout_seconds}s"
                    )
                    last_error.__cause__ = exc
                except (httpx.HTTPError, OSError) as exc:
                    last_error = LLMRequestError(
                        f"{provider} ({model}) network error: {exc}"
                    )
                    last_error.__cause__ = exc
                except Exception as exc:
                    raise LLMRequestError(
                        f"{provider} ({model}) request failed: {exc}"
                    ) from exc

                has_target_retry = (
                    attempt + 1 < target_budget
                    and total_attempts < self._max_total_attempts
                )
                if has_target_retry:
                    delay = self._compute_backoff_delay(attempt)
                    logger.warning(
                        "Retrying %s (%s) after attempt %d failed (%s); sleeping %.3fs",
                        provider,
                        model,
                        attempt + 1,
                        last_error,
                        delay,
                    )
                    await asyncio.sleep(delay)

            if target_idx + 1 < len(targets) and total_attempts < self._max_total_attempts:
                next_provider, next_model = targets[target_idx + 1]
                logger.warning(
                    "Falling back from %s (%s) to %s (%s) after %s",
                    provider,
                    model,
                    next_provider,
                    next_model,
                    last_error,
                )

        if last_error is not None:
            raise last_error
        raise LLMRequestError("No LLM targets configured.")

    async def generate_text(
        self,
        prompt: str,
        system_instruction: str | None = None,
        *,
        model: str | None = None,
    ) -> LLMResponse:
        """Send an async text generation request with retries and fallback."""
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("Prompt must be a non-empty string.")

        primary_model = (model or "").strip() or self._default_model
        raw_text, usage, actual_model, latency_ms = await self._call_with_resilience(
            prompt=prompt,
            primary_model=primary_model,
            system_instruction=system_instruction,
        )

        return LLMResponse(
            text=raw_text,
            model=actual_model,
            prompt_tokens=usage.prompt_tokens,
            completion_tokens=usage.completion_tokens,
            total_tokens=usage.total_tokens,
            latency_ms=latency_ms,
        )

    async def generate_structured(
        self,
        request: LLMRequest,
        response_schema: type[T],
    ) -> StructuredLLMResponse[T]:
        """Send an async structured generation request and validate JSON output."""
        primary_model = (request.model or "").strip() or self._default_model
        raw_text, usage, actual_model, latency_ms = await self._call_with_resilience(
            prompt=request.user_prompt,
            primary_model=primary_model,
            system_instruction=request.system_prompt,
            temperature=request.temperature,
            max_tokens=request.max_tokens,
            thinking_effort=request.thinking_effort,
            response_schema=response_schema,
        )

        data = response_schema.model_validate_json(raw_text)

        return StructuredLLMResponse[T](
            data=data,
            model=actual_model,
            prompt_tokens=usage.prompt_tokens,
            completion_tokens=usage.completion_tokens,
            total_tokens=usage.total_tokens,
            latency_ms=latency_ms,
        )
