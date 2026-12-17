from __future__ import annotations

import asyncio
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from dotenv import load_dotenv
from pydantic import ValidationError

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.llm_client import AsyncGeminiClient
from src.schemas import LLMRequest, RAGAnswer


async def main() -> None:
    load_dotenv()

    async with AsyncGeminiClient() as client:
        # 1. Live structured call returning a validated RAGAnswer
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
                print(f"Malformed JSON check passed (raised ValidationError): {exc.error_count()} error(s)")


if __name__ == "__main__":
    asyncio.run(main())
