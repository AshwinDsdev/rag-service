# Day 1 Spec — Base Async Gemini Client (`src/llm_client.py`)
- Data flow: `generate_text(prompt: str, system_instruction: str | None) -> LLMResponse` sends an async request via `google-genai` (`client.aio.models.generate_content`) and returns text + token usage + latency_ms.
- Config: Reads `GEMINI_API_KEY` from env; model defaults to configurable env var (e.g., `GEMINI_MODEL`).
- Input validation: Reject empty/whitespace-only prompts with `ValueError` before calling the API.
- Error states (Day 1): Raise typed `LLMConfigError` if API key is missing and `LLMRequestError` wrapping SDK API/network errors (retries/429 backoff + fallback model added on Day 3).
- Verification: `scripts/smoke_test.py` runs 1 live async call and prints response text, token counts, and latency.