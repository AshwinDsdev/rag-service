from __future__ import annotations

import os
import time
from dataclasses import dataclass

from dotenv import load_dotenv
from google import genai
from google.genai import errors, types

load_dotenv()

DEFAULT_MODEL = "gemini-3.5-flash-lite"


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


async def generate_text(
    prompt: str,
    system_instruction: str | None = None,
    *,
    model: str | None = None,
) -> LLMResponse:
    """Send an async text generation request to Gemini via `google-genai`.

    Args:
        prompt: User prompt text. Must be non-empty after stripping whitespace.
        system_instruction: Optional system instruction to guide model behavior.
        model: Optional model override; defaults to `GEMINI_MODEL` env var or `gemini-3.5-flash-lite`.

    Returns:
        LLMResponse containing generated text, model name, token usage, and latency in ms.

    Raises:
        ValueError: If `prompt` is empty or whitespace-only.
        LLMConfigError: If `GEMINI_API_KEY` is missing from the environment.
        LLMRequestError: If the Gemini API or underlying network request fails.
    """
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("Prompt must be a non-empty string.")

    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise LLMConfigError("Missing GEMINI_API_KEY environment variable.")

    target_model = (model or os.getenv("GEMINI_MODEL", "")).strip() or DEFAULT_MODEL
    config = (
        types.GenerateContentConfig(system_instruction=system_instruction)
        if system_instruction
        else None
    )

    client = genai.Client(api_key=api_key)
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
    finally:
        aclose = getattr(client.aio, "aclose", None)
        if callable(aclose):
            await aclose()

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
