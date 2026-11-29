"""Groq chat client for qwen/qwen3.8-27b (strong model) with rate-limit throttling and backoff."""

from __future__ import annotations

import os
import re
import time
from collections import deque

import groq

from toolbot.config import GROQ_CALL_TIMEOUT_S, GROQ_MODEL, GROQ_OPTIONS
from toolbot.llm.base import BaseLLMClient, LLMInfraError, RawCompletion

_RESET_DURATION_RE = re.compile(r"(?:(\d+(?:\.\d+)?)m)?(\d+(?:\.\d+)?)s")


def _parse_reset_seconds(val: str | None) -> float:
    if not val:
        return 0.0
    m = _RESET_DURATION_RE.fullmatch(val.strip())
    if m:
        mins = float(m.group(1) or 0.0)
        secs = float(m.group(2) or 0.0)
        return mins * 60.0 + secs
    try:
        return float(val)
    except ValueError:
        return 0.0


class GroqClient(BaseLLMClient):
    """Groq client with json_object mode and 80%-TPM throttling."""

    provider = "groq"

    def __init__(
        self,
        model_name: str = GROQ_MODEL,
        api_key: str | None = None,
        tpm_limit: int = 8000,
        throttle_ratio: float = 0.80,
        max_infra_retries: int = 4,
    ) -> None:
        self.model_name = model_name
        resolved_key = api_key or os.getenv("GROQ_API_KEY")
        if not resolved_key:
            raise ValueError("GROQ_API_KEY is not set.")
        self._client = groq.Groq(api_key=resolved_key, max_retries=0)
        self.tpm_budget = int(tpm_limit * throttle_ratio)
        self.max_infra_retries = max_infra_retries
        self._token_window: deque[tuple[float, int]] = deque()

    def _throttle_if_needed(self, estimated_next_tokens: int = 500) -> None:
        now = time.monotonic()
        while self._token_window and now - self._token_window[0][0] >= 60.0:
            self._token_window.popleft()
        used = sum(tok for _, tok in self._token_window)
        if used + estimated_next_tokens > self.tpm_budget and self._token_window:
            oldest_ts = self._token_window[0][0]
            sleep_s = max(0.0, 60.0 - (now - oldest_ts) + 0.25)
            if sleep_s > 0:
                time.sleep(sleep_s)

    def _record_tokens(self, tokens: int) -> None:
        now = time.monotonic()
        self._token_window.append((now, tokens))
        while self._token_window and now - self._token_window[0][0] >= 60.0:
            self._token_window.popleft()

    def chat(self, messages: list[dict[str, str]], *, timeout_s: float | None = None) -> RawCompletion:
        effective_timeout = timeout_s if timeout_s is not None else GROQ_CALL_TIMEOUT_S
        infra_retries = 0

        use_response_format = not GROQ_OPTIONS.get("skip_response_format", False)

        while True:
            self._throttle_if_needed()
            t0 = time.perf_counter()
            try:
                create_kwargs: dict = dict(
                    model=self.model_name,
                    messages=messages,  # type: ignore[arg-type]
                    temperature=GROQ_OPTIONS["temperature"],
                    max_completion_tokens=GROQ_OPTIONS["max_completion_tokens"],
                    timeout=effective_timeout,
                )
                if use_response_format:
                    create_kwargs["response_format"] = {"type": "json_object"}
                # reasoning_effort is only set for reasoning-capable models
                if "reasoning_effort" in GROQ_OPTIONS:
                    create_kwargs["reasoning_effort"] = GROQ_OPTIONS["reasoning_effort"]
                raw_resp = self._client.chat.completions.with_raw_response.create(**create_kwargs)
            except groq.RateLimitError as exc:
                infra_retries += 1
                if infra_retries > self.max_infra_retries:
                    raise LLMInfraError(f"Groq rate limit exceeded: {exc}", code="RATE_LIMIT_429", retryable=True) from exc
                retry_after = 0.0
                if getattr(exc, "response", None) is not None:
                    retry_after = _parse_reset_seconds(exc.response.headers.get("retry-after"))
                time.sleep(max(retry_after, min(2.0 ** infra_retries, 30.0)))
                continue
            except groq.APITimeoutError as exc:
                infra_retries += 1
                if infra_retries > self.max_infra_retries:
                    raise LLMInfraError(f"Groq timeout: {exc}", code="TIMEOUT", retryable=True) from exc
                time.sleep(min(2.0 ** infra_retries, 15.0))
                continue
            except groq.APIStatusError as exc:
                if exc.status_code >= 500 and infra_retries < self.max_infra_retries:
                    infra_retries += 1
                    time.sleep(min(2.0 ** infra_retries, 15.0))
                    continue
                raise LLMInfraError(f"Groq API error ({exc.status_code}): {exc.message}", code=f"HTTP_{exc.status_code}") from exc

            latency_ms = int((time.perf_counter() - t0) * 1000)
            headers = {
                k.lower(): v
                for k, v in raw_resp.headers.items()
                if k.lower().startswith("x-ratelimit-") or k.lower() == "retry-after"
            }
            parsed = raw_resp.parse()
            choice = parsed.choices[0]
            finish_reason = choice.finish_reason
            content = choice.message.content or ""

            usage = parsed.usage
            prompt_tokens = int(getattr(usage, "prompt_tokens", 0) or 0)
            completion_tokens = int(getattr(usage, "completion_tokens", 0) or 0)
            details = getattr(usage, "completion_tokens_details", None)
            reasoning_tokens = int(getattr(details, "reasoning_tokens", 0) or 0) if details else 0

            self._record_tokens(prompt_tokens + completion_tokens)

            if finish_reason == "length":
                raise LLMInfraError(
                    "Groq response truncated (finish_reason=length); increase max_completion_tokens.",
                    code="FINISH_REASON_LENGTH",
                    retryable=False,
                )

            if not content.strip() and finish_reason == "stop":
                raise LLMInfraError(
                    "Groq returned empty content with finish_reason=stop. "
                    "Model may not support this configuration.",
                    code="EMPTY_CONTENT",
                    retryable=False,
                )

            return RawCompletion(
                text=content,
                latency_ms=latency_ms,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                reasoning_tokens=reasoning_tokens,
                finish_reason=finish_reason,
                model_digest=parsed.model,
                infra_retries=infra_retries,
                rate_limit_headers=headers,
            )
