# Day 3 Spec — Production Resilience & Cross-Provider Fallback (`src/llm_client.py`)

- **Timeout & Client Lifecycle (`AsyncGeminiClient`):**
  - Enforce a configurable per-request timeout (`timeout_seconds: float = 20.0`) via `asyncio.wait_for` so no LLM call hangs during downtime.
  - Pool one `genai.Client` (with `HttpOptions(retry_options=HttpRetryOptions(attempts=1))` to disable SDK double-retries) and one `httpx.AsyncClient` (when `MISTRAL_API_KEY` is configured) inside `async with` (`__aenter__` / `__aexit__`).
- **Retry Policy & Backoff:**
  - Bound retries to `max_attempts: int = 3` per model target (`max_total_attempts: int = 5` across the chain) with `base_delay: float = 0.3` (300ms) and `max_delay: float = 10.0`.
  - Use **exponential backoff + Full Jitter**: `random.uniform(0, min(max_delay, base_delay * (2 ** attempt)))`.
  - **Retryable (transient):** HTTP `408`, `429`, `500`, `502`, `503`, `504`, `asyncio.TimeoutError`, and network errors (`httpx.HTTPError`, `OSError`).
  - **Fail-fast (0 retries, no fallback):** HTTP `400`, `401`, `403`, `404`, `LLMConfigError`, `ValueError`, and Pydantic `ValidationError`.
- **Fallback Routing Chain:**
  - Ordered targets: `[("gemini", primary_model), ("gemini", GEMINI_FALLBACK_MODEL), ("mistral", MISTRAL_MODEL)]` (skipping unset or duplicate targets; Mistral enabled only when `MISTRAL_API_KEY` is present).
  - Mistral calls `POST https://api.mistral.ai/v1/chat/completions` over the pooled `httpx.AsyncClient`, passing `response_format` JSON schema for structured requests.
  - Always report the **actual model that succeeded** in `response.model`.
- **Single Shared Resilience Path (Zero Duplication):**
  - Both `generate_text()` and `generate_structured()` delegate transport execution to one private `_call_with_resilience(...)` helper returning `(raw_text, usage, actual_model, latency_ms)`.
  - `generate_structured()` runs `response_schema.model_validate_json(raw_text)` **outside** the resilience `try/except` so schema failures raise `ValidationError` cleanly.
- **Deterministic Verification (`scripts/smoke_test.py`):**
  - Keep the live structured `RAGAnswer` call and malformed-JSON `ValidationError` check.
  - Add mocked checks (patching `asyncio.sleep` to be instant) verifying:
    1. HTTP `429` retries with backoff and recovers.
    2. Repeated `TimeoutError` on Gemini primary + backup automatically falls back to Mistral (`result.model == mistral_model`).
    3. HTTP `400` fails fast in 1 attempt (0 retries, no fallback).