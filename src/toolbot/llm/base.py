"""Base LLM client interface and normalized completion record."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field


class LLMInfraError(Exception):
    """Raised on provider/infrastructure failures (429, timeout, length truncation)."""

    def __init__(self, message: str, *, code: str = "INFRA_ERROR", retryable: bool = False) -> None:
        super().__init__(message)
        self.message = message
        self.code = code
        self.retryable = retryable


@dataclass
class RawCompletion:
    """Normalized response from a single LLM chat completion call."""

    text: str
    latency_ms: int
    prompt_tokens: int = 0
    completion_tokens: int = 0
    reasoning_tokens: int = 0
    finish_reason: str | None = None
    model_digest: str | None = None
    infra_retries: int = 0
    rate_limit_headers: dict[str, str] = field(default_factory=dict)


class BaseLLMClient(ABC):
    """Abstract interface implemented by Ollama, Groq, and Scripted clients."""

    provider: str
    model_name: str

    @abstractmethod
    def chat(self, messages: list[dict[str, str]], *, timeout_s: float | None = None) -> RawCompletion:
        """Send chat messages and return a RawCompletion."""
