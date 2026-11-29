"""Deterministic scripted LLM client for unit tests and CI (no network)."""

from __future__ import annotations

from collections import deque
from typing import Callable

from toolbot.llm.base import BaseLLMClient, LLMInfraError, RawCompletion


class ScriptedLLMClient(BaseLLMClient):
    """Returns pre-programmed responses or raises scripted exceptions per turn."""

    provider = "scripted"

    def __init__(
        self,
        responses: list[str | RawCompletion | Exception | Callable[[list[dict[str, str]]], str | RawCompletion]],
        model_name: str = "scripted-mock",
    ) -> None:
        self.model_name = model_name
        self._queue: deque = deque(responses)
        self.calls: list[list[dict[str, str]]] = []

    def chat(self, messages: list[dict[str, str]], *, timeout_s: float | None = None) -> RawCompletion:
        self.calls.append([dict(m) for m in messages])
        if not self._queue:
            raise LLMInfraError("ScriptedLLMClient ran out of responses.", code="SCRIPT_EXHAUSTED")

        item = self._queue.popleft()
        if callable(item) and not isinstance(item, Exception):
            item = item(messages)

        if isinstance(item, Exception):
            raise item
        if isinstance(item, RawCompletion):
            return item
        return RawCompletion(text=str(item), latency_ms=1, prompt_tokens=10, completion_tokens=10)
