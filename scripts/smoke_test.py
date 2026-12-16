from __future__ import annotations

import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.llm_client import generate_text


async def main() -> None:
    response = await generate_text(
        prompt="Reply with one short sentence confirming the Gemini client works.",
        system_instruction="Be concise.",
    )
    print(f"Model: {response.model}")
    print(f"Response: {response.text}")
    print(
        "Tokens: "
        f"prompt={response.prompt_tokens}, "
        f"completion={response.completion_tokens}, "
        f"total={response.total_tokens}"
    )
    print(f"Latency: {response.latency_ms:.2f} ms")


if __name__ == "__main__":
    asyncio.run(main())
