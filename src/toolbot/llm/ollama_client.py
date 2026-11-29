"""Ollama /api/chat client with pinned decoding options and JSON mode."""

from __future__ import annotations

import time
from typing import Any

import httpx

from toolbot.config import (
    OLLAMA_BASE_URL,
    OLLAMA_CALL_TIMEOUT_S,
    OLLAMA_KEEP_ALIVE,
    OLLAMA_MODEL,
    OLLAMA_OPTIONS,
)
from toolbot.llm.base import BaseLLMClient, LLMInfraError, RawCompletion


class OllamaClient(BaseLLMClient):
    """HTTPX-based client for local Ollama /api/chat."""

    provider = "ollama"

    def __init__(
        self,
        model_name: str = OLLAMA_MODEL,
        base_url: str = OLLAMA_BASE_URL,
        options: dict[str, Any] | None = None,
        keep_alive: str = OLLAMA_KEEP_ALIVE,
    ) -> None:
        self.model_name = model_name
        self.base_url = base_url.rstrip("/")
        self.options = dict(OLLAMA_OPTIONS if options is None else options)
        self.keep_alive = keep_alive
        self._digest: str | None = None

    def _fetch_digest(self) -> str | None:
        if self._digest is not None:
            return self._digest
        try:
            resp = httpx.post(
                f"{self.base_url}/api/show",
                json={"name": self.model_name},
                timeout=10.0,
            )
            if resp.status_code == 200:
                data = resp.json()
                self._digest = data.get("details", {}).get("digest") or data.get("digest")
        except httpx.HTTPError:
            pass
        return self._digest

    def chat(self, messages: list[dict[str, str]], *, timeout_s: float | None = None) -> RawCompletion:
        effective_timeout = timeout_s if timeout_s is not None else OLLAMA_CALL_TIMEOUT_S
        payload = {
            "model": self.model_name,
            "messages": messages,
            "stream": False,
            "format": "json",
            "keep_alive": self.keep_alive,
            "options": self.options,
        }
        t0 = time.perf_counter()
        try:
            resp = httpx.post(
                f"{self.base_url}/api/chat",
                json=payload,
                timeout=effective_timeout,
            )
            resp.raise_for_status()
        except httpx.TimeoutException as exc:
            raise LLMInfraError(f"Ollama request timed out after {effective_timeout}s", code="TIMEOUT", retryable=True) from exc
        except httpx.HTTPError as exc:
            raise LLMInfraError(f"Ollama HTTP error: {exc}", code="HTTP_ERROR", retryable=True) from exc

        latency_ms = int((time.perf_counter() - t0) * 1000)
        data = resp.json()
        text = data.get("message", {}).get("content", "")
        done_reason = data.get("done_reason")
        if done_reason == "length" and not text.strip():
            raise LLMInfraError("Ollama truncated output with empty content", code="FINISH_REASON_LENGTH")

        return RawCompletion(
            text=text,
            latency_ms=latency_ms,
            prompt_tokens=int(data.get("prompt_eval_count") or 0),
            completion_tokens=int(data.get("eval_count") or 0),
            finish_reason=done_reason,
            model_digest=self._fetch_digest(),
        )
