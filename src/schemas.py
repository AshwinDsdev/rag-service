from __future__ import annotations

from typing import Generic, Literal, TypeVar

from pydantic import BaseModel, ConfigDict, Field, field_validator

T = TypeVar("T", bound=BaseModel)


class LLMRequest(BaseModel):
    """Validated input parameters for an LLM generation request."""

    model_config = ConfigDict(extra="forbid")

    user_prompt: str
    system_prompt: str | None = None
    model: str | None = None
    temperature: float = Field(0.2, ge=0.0, le=2.0)
    max_tokens: int = Field(1024, gt=0, le=8192)
    thinking_effort: Literal["low", "medium", "high"] | None = None

    @field_validator("user_prompt")
    @classmethod
    def validate_user_prompt(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("user_prompt must not be empty or whitespace-only.")
        return stripped


class RAGAnswer(BaseModel):
    """Sample structured output schema for grounded RAG answers."""

    model_config = ConfigDict(str_strip_whitespace=True)

    answer: str
    citations: list[str]
    confidence: float = Field(ge=0.0, le=1.0)

    @field_validator("answer")
    @classmethod
    def validate_answer(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("answer must not be empty or whitespace-only.")
        return stripped

    @field_validator("citations")
    @classmethod
    def validate_citations(cls, value: list[str]) -> list[str]:
        cleaned: list[str] = []
        for item in value:
            stripped = item.strip()
            if not stripped:
                raise ValueError("citations must not contain blank items.")
            cleaned.append(stripped)
        return cleaned


class StructuredLLMResponse(BaseModel, Generic[T]):
    """Validated structured LLM response along with usage and latency metadata."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    data: T
    model: str
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None
    latency_ms: float
