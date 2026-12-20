from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import httpx
from dotenv import load_dotenv
from google.genai import errors
from pydantic import ValidationError

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.llm_client import (
    MISTRAL_CHAT_COMPLETIONS_URL,
    AsyncGeminiClient,
    LLMRequestError,
)
from src.schemas import LLMRequest, RAGAnswer


def _make_gemini_api_error(code: int, message: str) -> errors.APIError:
    return errors.APIError(code, {"error": {"message": message}})


def _make_gemini_response(text: str) -> SimpleNamespace:
    return SimpleNamespace(
        text=text,
        usage_metadata=SimpleNamespace(
            prompt_token_count=12,
            candidates_token_count=8,
            total_token_count=20,
        ),
    )


def _make_mistral_response(content: str) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "choices": [{"message": {"content": content}}],
            "usage": {
                "prompt_tokens": 10,
                "completion_tokens": 6,
                "total_tokens": 16,
            },
        },
        request=httpx.Request("POST", MISTRAL_CHAT_COMPLETIONS_URL),
    )


async def run_resilience_checks(request: LLMRequest) -> None:
    primary_model = "gemini-primary-test"
    backup_model = "gemini-backup-test"
    mistral_model = "mistral-small-test"
    valid_json = json.dumps(
        {
            "answer": "Acme Corp reported Q4 revenue of $12.5M.",
            "citations": ["doc-1"],
            "confidence": 0.95,
        }
    )

    async with AsyncGeminiClient(
        api_key="test-gemini-key",
        default_model=primary_model,
        fallback_model=backup_model,
        mistral_api_key="test-mistral-key",
        mistral_model=mistral_model,
    ) as client:
        # 3. HTTP 429 retries with backoff and recovers
        retry_mock = AsyncMock(
            side_effect=[
                _make_gemini_api_error(429, "Rate limit exceeded"),
                _make_gemini_response(valid_json),
            ]
        )
        post_mock = AsyncMock()
        sleep_mock = AsyncMock()
        with (
            patch.object(
                client._get_client().aio.models,
                "generate_content",
                new=retry_mock,
            ),
            patch.object(client._get_http_client(), "post", new=post_mock),
            patch("src.llm_client.asyncio.sleep", new=sleep_mock),
        ):
            result = await client.generate_structured(request, RAGAnswer)
        assert result.model == primary_model
        assert retry_mock.await_count == 2
        assert sleep_mock.await_count == 1
        assert post_mock.await_count == 0
        print(
            "HTTP 429 retry check passed "
            f"(attempts={retry_mock.await_count}, sleeps={sleep_mock.await_count}, model={result.model})"
        )

        # 4. Repeated TimeoutError on Gemini primary + backup falls back to Mistral
        gemini_models_called: list[str] = []

        async def timeout_side_effect(*args: object, **kwargs: object) -> None:
            gemini_models_called.append(str(kwargs.get("model", "")))
            raise asyncio.TimeoutError("Request timed out")

        timeout_mock = AsyncMock(side_effect=timeout_side_effect)
        mistral_mock = AsyncMock(return_value=_make_mistral_response(valid_json))
        sleep_mock = AsyncMock()
        with (
            patch.object(
                client._get_client().aio.models,
                "generate_content",
                new=timeout_mock,
            ),
            patch.object(client._get_http_client(), "post", new=mistral_mock),
            patch("src.llm_client.asyncio.sleep", new=sleep_mock),
        ):
            result = await client.generate_structured(request, RAGAnswer)
        assert result.model == mistral_model
        assert primary_model in gemini_models_called
        assert backup_model in gemini_models_called
        assert timeout_mock.await_count == 4
        assert mistral_mock.await_count == 1
        print(
            "Timeout fallback check passed "
            f"(gemini_calls={gemini_models_called}, mistral_calls={mistral_mock.await_count}, model={result.model})"
        )

        # 5. HTTP 400 fails fast in 1 attempt (0 retries, no fallback)
        fail_fast_mock = AsyncMock(
            side_effect=_make_gemini_api_error(400, "Bad request")
        )
        post_mock = AsyncMock()
        sleep_mock = AsyncMock()
        with (
            patch.object(
                client._get_client().aio.models,
                "generate_content",
                new=fail_fast_mock,
            ),
            patch.object(client._get_http_client(), "post", new=post_mock),
            patch("src.llm_client.asyncio.sleep", new=sleep_mock),
        ):
            try:
                await client.generate_structured(request, RAGAnswer)
                raise AssertionError("Expected LLMRequestError for HTTP 400")
            except LLMRequestError as exc:
                assert exc.status_code == 400
        assert fail_fast_mock.await_count == 1
        assert sleep_mock.await_count == 0
        assert post_mock.await_count == 0
        print(
            "HTTP 400 fail-fast check passed "
            f"(attempts={fail_fast_mock.await_count}, sleeps={sleep_mock.await_count}, fallback_calls={post_mock.await_count})"
        )


async def main() -> None:
    load_dotenv()

    request = LLMRequest(
        user_prompt=(
            "Context: [doc-1] Acme Corp reported Q4 revenue of $12.5M, up 15% YoY. "
            "Question: What was Acme Corp's Q4 revenue?"
        ),
        system_prompt=(
            "Answer using only the provided context. "
            "Cite source IDs in citations and estimate confidence between 0 and 1."
        ),
    )

    async with AsyncGeminiClient() as client:
        # 1. Live structured call returning a validated RAGAnswer
        result = await client.generate_structured(request, RAGAnswer)
        print(f"Model: {result.model}")
        print(f"Answer: {result.data.answer}")
        print(f"Citations: {result.data.citations}")
        print(f"Confidence: {result.data.confidence}")
        print(
            "Tokens: "
            f"prompt={result.prompt_tokens}, "
            f"completion={result.completion_tokens}, "
            f"total={result.total_tokens}"
        )
        print(f"Latency: {result.latency_ms:.2f} ms")

        # 2. Invalid JSON check confirming ValidationError raises cleanly
        malformed_response = SimpleNamespace(
            text="{not valid json",
            usage_metadata=None,
        )
        with patch.object(
            client._get_client().aio.models,
            "generate_content",
            new=AsyncMock(return_value=malformed_response),
        ):
            try:
                await client.generate_structured(request, RAGAnswer)
                raise AssertionError("Expected ValidationError for malformed JSON")
            except ValidationError as exc:
                print(
                    "Malformed JSON check passed "
                    f"(raised ValidationError): {exc.error_count()} error(s)"
                )

    await run_resilience_checks(request)


if __name__ == "__main__":
    asyncio.run(main())
