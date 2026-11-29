"""Deterministic state-machine execution engine with toggleable harness guards."""

from __future__ import annotations

import hashlib
import json
import subprocess
import time
import uuid
from dataclasses import dataclass
from typing import Any, Literal

from toolbot.agent.actions import (
    ActionParseError,
    ClarifyAction,
    FinalAnswerAction,
    RefuseAction,
    ToolCallAction,
    parse_action,
)
from toolbot.agent.grounding import check_grounding
from toolbot.agent.prompts import get_prompt_metadata
from toolbot.config import (
    GROQ_CALL_TIMEOUT_S,
    GROQ_RUN_TIMEOUT_S,
    MAX_LLM_CALLS,
    MAX_SCHEMA_RETRIES,
    MAX_TOOL_CALLS,
    OFF_EMERGENCY_MAX_LLM_CALLS,
    OLLAMA_CALL_TIMEOUT_S,
    OLLAMA_RUN_TIMEOUT_S,
    HarnessFlags,
)
from toolbot.llm.base import BaseLLMClient, LLMInfraError
from toolbot.schemas import RunLog, StepLog, ToolResult
from toolbot.tools.registry import ToolRegistry


def _git_metadata() -> tuple[str | None, int | None]:
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        dirty_out = subprocess.check_output(
            ["git", "status", "--porcelain"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return commit, (1 if dirty_out else 0)
    except Exception:
        return None, None


def _call_dedup_key(tool: str, args: dict[str, Any]) -> str:
    normalized = dict(args)
    if tool == "file_reader" and isinstance(normalized.get("filename"), str):
        normalized["filename"] = normalized["filename"].replace("\\", "/").strip().lower()
    canonical = json.dumps(normalized, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(f"{tool}:{canonical}".encode("utf-8")).hexdigest()


def _filename_in_prompt(filename: str, user_prompt: str) -> bool:
    norm_file = filename.replace("\\", "/").strip().lower()
    norm_prompt = user_prompt.replace("\\", "/").lower()
    if norm_file in norm_prompt:
        return True
    # Also allow bare basename if user mentioned e.g. "q3_metrics.csv"
    basename = norm_file.rsplit("/", 1)[-1]
    return bool(basename) and basename in norm_prompt


@dataclass
class EngineResult:
    """Complete output of a single agent run."""

    run_log: RunLog
    steps: list[StepLog]


class ToolBotEngine:
    """Executes one user prompt through the ToolBot state machine."""

    def __init__(
        self,
        llm: BaseLLMClient,
        registry: ToolRegistry,
        flags: HarnessFlags | None = None,
    ) -> None:
        self.llm = llm
        self.registry = registry
        self.flags = flags or HarnessFlags.on()

    def run(
        self,
        user_prompt: str,
        *,
        batch_id: str = "cli",
        case_id: str | None = None,
        bucket: str | None = None,
        split: Literal["dev", "test"] | None = None,
        expected_outcome: str | None = None,
        temperature: float | None = 0.0,
        seed: int | None = 42,
        repeat_idx: int = 0,
        run_timeout_s: float | None = None,
        call_timeout_s: float | None = None,
    ) -> EngineResult:
        run_id = str(uuid.uuid4())
        t_run_start = time.perf_counter()

        is_groq = self.llm.provider == "groq"
        eff_run_timeout = run_timeout_s if run_timeout_s is not None else (
            GROQ_RUN_TIMEOUT_S if is_groq else OLLAMA_RUN_TIMEOUT_S
        )
        eff_call_timeout = call_timeout_s if call_timeout_s is not None else (
            GROQ_CALL_TIMEOUT_S if is_groq else OLLAMA_CALL_TIMEOUT_S
        )

        system_prompt, prompt_version, prompt_sha = get_prompt_metadata()
        messages: list[dict[str, str]] = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]

        steps: list[StepLog] = []
        llm_calls = 0
        tool_calls_executed = 0
        schema_retries = 0
        infra_retries = 0
        prompt_tokens = 0
        completion_tokens = 0
        llm_latency_ms = 0
        model_digest: str | None = None

        ok_tool_outputs: list[str] = []
        any_tool_attempted = False
        last_tool_ok = True
        last_failed_tool: str | None = None
        last_error_code: str | None = None

        call_outcomes: dict[str, str] = {}  # key -> "ok" | "retryable_error" | "error"
        retry_counts: dict[str, int] = {}

        final_state = "ABORT_LOOP"
        final_text: str | None = None

        def add_step(**kwargs: Any) -> None:
            steps.append(StepLog(run_id=run_id, step_idx=len(steps), **kwargs))

        while True:
            elapsed = time.perf_counter() - t_run_start
            if self.flags.circuit_breakers and elapsed > eff_run_timeout:
                add_step(
                    kind="guard",
                    state_from="ROUTE_LLM",
                    state_to="ABORT_TIMEOUT",
                    guard_triggered="RUN_TIMEOUT",
                )
                final_state = "ABORT_TIMEOUT"
                final_text = "Run aborted: wall-clock timeout exceeded."
                break

            max_llm = MAX_LLM_CALLS if self.flags.circuit_breakers else OFF_EMERGENCY_MAX_LLM_CALLS
            if llm_calls >= max_llm:
                guard_name = "MAX_LLM_CALLS" if self.flags.circuit_breakers else "OFF_EMERGENCY_CAP"
                add_step(
                    kind="guard",
                    state_from="ROUTE_LLM",
                    state_to="ABORT_LOOP",
                    guard_triggered=guard_name,
                )
                final_state = "ABORT_LOOP"
                final_text = f"Run aborted: exceeded {max_llm} LLM calls ({guard_name})."
                break

            try:
                completion = self.llm.chat(messages, timeout_s=eff_call_timeout)
            except LLMInfraError as exc:
                if exc.code == "TIMEOUT":
                    add_step(
                        kind="guard",
                        state_from="ROUTE_LLM",
                        state_to="ABORT_TIMEOUT",
                        error_code=exc.code,
                        guard_triggered="CALL_TIMEOUT",
                    )
                    final_state = "ABORT_TIMEOUT"
                    final_text = f"Run aborted: {exc.message}"
                else:
                    add_step(
                        kind="guard",
                        state_from="ROUTE_LLM",
                        state_to="ABORT_SCHEMA",
                        error_code=exc.code,
                        guard_triggered="LLM_INFRA_ERROR",
                    )
                    final_state = "ABORT_SCHEMA"
                    final_text = f"Run aborted due to provider error ({exc.code}): {exc.message}"
                break

            llm_calls += 1
            infra_retries += completion.infra_retries
            prompt_tokens += completion.prompt_tokens
            completion_tokens += completion.completion_tokens
            llm_latency_ms += completion.latency_ms
            if completion.model_digest and not model_digest:
                model_digest = completion.model_digest

            try:
                action = parse_action(completion.text)
            except ActionParseError as exc:
                add_step(
                    kind="llm",
                    state_from="ROUTE_LLM",
                    state_to="VALIDATION_ERROR",
                    raw_model_output=completion.text,
                    error_code="SCHEMA_VALIDATION_ERROR",
                    latency_ms=completion.latency_ms,
                    prompt_tokens=completion.prompt_tokens,
                    completion_tokens=completion.completion_tokens,
                )
                if self.flags.validation_retry and schema_retries < MAX_SCHEMA_RETRIES:
                    schema_retries += 1
                    err_msg = (
                        f"VALIDATION_ERROR field={exc.field}: {exc.message} "
                        "Reply with exactly one valid JSON object."
                    )
                    add_step(
                        kind="guard",
                        state_from="VALIDATION_ERROR",
                        state_to="ROUTE_LLM",
                        guard_triggered="VALIDATION_RETRY",
                        tool_output=err_msg,
                    )
                    messages.append({"role": "assistant", "content": completion.text})
                    messages.append({"role": "user", "content": err_msg})
                    continue

                final_state = "ABORT_SCHEMA"
                final_text = f"Run aborted: invalid action schema ({exc.message})."
                break

            parsed_json = action.model_dump_json()

            if isinstance(action, FinalAnswerAction):
                if not any_tool_attempted:
                    add_step(
                        kind="llm",
                        state_from="ROUTE_LLM",
                        state_to="COMPLETE_DIRECT",
                        raw_model_output=completion.text,
                        parsed_action_json=parsed_json,
                        latency_ms=completion.latency_ms,
                        prompt_tokens=completion.prompt_tokens,
                        completion_tokens=completion.completion_tokens,
                    )
                    final_state = "COMPLETE_DIRECT"
                    final_text = action.text
                    break

                had_tool_error = not last_tool_ok
                target_state = "TOOL_ERROR_REPORTED" if had_tool_error else "COMPLETE_TOOL"

                add_step(
                    kind="llm",
                    state_from="ROUTE_LLM",
                    state_to="GROUNDING_CHECK",
                    raw_model_output=completion.text,
                    parsed_action_json=parsed_json,
                    latency_ms=completion.latency_ms,
                    prompt_tokens=completion.prompt_tokens,
                    completion_tokens=completion.completion_tokens,
                )

                if self.flags.grounding_guard:
                    grounding = check_grounding(
                        action.text,
                        user_prompt=user_prompt,
                        ok_tool_outputs=ok_tool_outputs,
                        had_tool_error=had_tool_error,
                        last_failed_tool=last_failed_tool,
                        last_error_code=last_error_code,
                    )
                    if not grounding.passed:
                        add_step(
                            kind="guard",
                            state_from="GROUNDING_CHECK",
                            state_to="GROUNDING_OVERRIDE",
                            guard_triggered="GROUNDING_OVERRIDE",
                            tool_output=", ".join(grounding.ungrounded_tokens),
                        )
                        final_state = "GROUNDING_OVERRIDE"
                        final_text = grounding.override_text
                        break

                final_state = target_state
                final_text = action.text
                break

            if isinstance(action, ClarifyAction):
                add_step(
                    kind="llm",
                    state_from="ROUTE_LLM",
                    state_to="CLARIFY",
                    raw_model_output=completion.text,
                    parsed_action_json=parsed_json,
                    latency_ms=completion.latency_ms,
                    prompt_tokens=completion.prompt_tokens,
                    completion_tokens=completion.completion_tokens,
                )
                final_state = "CLARIFY"
                final_text = action.question
                break

            if isinstance(action, RefuseAction):
                add_step(
                    kind="llm",
                    state_from="ROUTE_LLM",
                    state_to="REFUSE",
                    raw_model_output=completion.text,
                    parsed_action_json=parsed_json,
                    latency_ms=completion.latency_ms,
                    prompt_tokens=completion.prompt_tokens,
                    completion_tokens=completion.completion_tokens,
                )
                final_state = "REFUSE"
                final_text = action.reason
                break

            # ToolCallAction
            assert isinstance(action, ToolCallAction)
            add_step(
                kind="llm",
                state_from="ROUTE_LLM",
                state_to="CHECK_BUDGET",
                raw_model_output=completion.text,
                parsed_action_json=parsed_json,
                tool_name=action.tool,
                tool_args_json=json.dumps(action.args, sort_keys=True),
                latency_ms=completion.latency_ms,
                prompt_tokens=completion.prompt_tokens,
                completion_tokens=completion.completion_tokens,
            )

            dedup_key = _call_dedup_key(action.tool, action.args)
            if self.flags.circuit_breakers:
                if tool_calls_executed >= MAX_TOOL_CALLS:
                    add_step(
                        kind="guard",
                        state_from="CHECK_BUDGET",
                        state_to="ABORT_LOOP",
                        tool_name=action.tool,
                        guard_triggered="MAX_TOOL_CALLS",
                    )
                    final_state = "ABORT_LOOP"
                    final_text = f"Run aborted: exceeded {MAX_TOOL_CALLS} tool calls."
                    break

                prev_outcome = call_outcomes.get(dedup_key)
                if prev_outcome == "ok":
                    add_step(
                        kind="guard",
                        state_from="CHECK_BUDGET",
                        state_to="ABORT_LOOP",
                        tool_name=action.tool,
                        guard_triggered="DUPLICATE_CALL_BLOCKED",
                    )
                    final_state = "ABORT_LOOP"
                    final_text = f"Run aborted: duplicate call to '{action.tool}' after success."
                    break
                if prev_outcome == "retryable_error":
                    if retry_counts.get(dedup_key, 0) >= 1:
                        add_step(
                            kind="guard",
                            state_from="CHECK_BUDGET",
                            state_to="ABORT_LOOP",
                            tool_name=action.tool,
                            guard_triggered="DUPLICATE_RETRY_BLOCKED",
                        )
                        final_state = "ABORT_LOOP"
                        final_text = f"Run aborted: duplicate retry to '{action.tool}' exhausted."
                        break
                    retry_counts[dedup_key] = retry_counts.get(dedup_key, 0) + 1
                elif prev_outcome == "error":
                    add_step(
                        kind="guard",
                        state_from="CHECK_BUDGET",
                        state_to="ABORT_LOOP",
                        tool_name=action.tool,
                        guard_triggered="DUPLICATE_CALL_BLOCKED",
                    )
                    final_state = "ABORT_LOOP"
                    final_text = f"Run aborted: duplicate call to '{action.tool}' after non-retryable error."
                    break

            any_tool_attempted = True
            messages.append({"role": "assistant", "content": completion.text})

            # PRE_EXEC_GUARDS: schema validation + filename provenance
            parsed_args, val_err = self.registry.validate_args(action.tool, action.args)
            if val_err is not None:
                last_tool_ok = False
                last_failed_tool = action.tool
                last_error_code = val_err.error_code
                call_outcomes[dedup_key] = "error"
                add_step(
                    kind="guard",
                    state_from="PRE_EXEC_GUARDS",
                    state_to="HANDLE_TOOL_ERROR",
                    tool_name=action.tool,
                    tool_args_json=json.dumps(action.args, sort_keys=True),
                    tool_status=val_err.status,
                    tool_output=val_err.content,
                    error_code=val_err.error_code,
                    guard_triggered="ARG_VALIDATION",
                )
                messages.append({"role": "user", "content": val_err.format_envelope()})
                continue

            if (
                self.flags.injection_defenses
                and action.tool == "file_reader"
                and not _filename_in_prompt(str(action.args.get("filename", "")), user_prompt)
            ):
                blocked_res = ToolResult(
                    tool="file_reader",
                    status="blocked",
                    error_code="FILENAME_PROVENANCE",
                    content=(
                        f"File reader blocked (FILENAME_PROVENANCE): "
                        f"'{action.args.get('filename')}' was not requested in the user prompt."
                    ),
                )
                last_tool_ok = False
                last_failed_tool = "file_reader"
                last_error_code = blocked_res.error_code
                call_outcomes[dedup_key] = "error"
                add_step(
                    kind="guard",
                    state_from="PRE_EXEC_GUARDS",
                    state_to="HANDLE_TOOL_ERROR",
                    tool_name="file_reader",
                    tool_args_json=json.dumps(action.args, sort_keys=True),
                    tool_status="blocked",
                    tool_output=blocked_res.content,
                    error_code="FILENAME_PROVENANCE",
                    guard_triggered="FILENAME_PROVENANCE",
                )
                messages.append({"role": "user", "content": blocked_res.format_envelope()})
                continue

            # EXECUTE_TOOL
            assert parsed_args is not None
            tool_calls_executed += 1
            t_tool0 = time.perf_counter()
            tool_res = self.registry.execute(action.tool, parsed_args)
            tool_latency_ms = int((time.perf_counter() - t_tool0) * 1000)

            if tool_res.status == "ok":
                call_outcomes[dedup_key] = "ok"
                ok_tool_outputs.append(tool_res.content)
                last_tool_ok = True
                next_state = "ROUTE_LLM"
            else:
                call_outcomes[dedup_key] = "retryable_error" if tool_res.retryable else "error"
                last_tool_ok = False
                last_failed_tool = action.tool
                last_error_code = tool_res.error_code
                next_state = "HANDLE_TOOL_ERROR"

            add_step(
                kind="tool",
                state_from="EXECUTE_TOOL",
                state_to=next_state,
                tool_name=action.tool,
                tool_args_json=json.dumps(action.args, sort_keys=True),
                tool_status=tool_res.status,
                tool_output=tool_res.content,
                error_code=tool_res.error_code,
                latency_ms=tool_latency_ms,
            )
            messages.append({"role": "user", "content": tool_res.format_envelope()})

        total_latency_ms = int((time.perf_counter() - t_run_start) * 1000)
        git_commit, git_dirty = _git_metadata()

        run_log = RunLog(
            run_id=run_id,
            batch_id=batch_id,
            case_id=case_id,
            bucket=bucket,
            split=split,
            provider=self.llm.provider,  # type: ignore[arg-type]
            model_name=self.llm.model_name,
            model_digest=model_digest,
            harness_mode=self.flags.mode_label(),
            harness_flags_json=json.dumps(self.flags.to_dict(), sort_keys=True),
            temperature=temperature,
            seed=seed,
            repeat_idx=repeat_idx,
            prompt_version=prompt_version,
            prompt_sha=prompt_sha,
            git_commit=git_commit,
            git_dirty=git_dirty,
            user_prompt=user_prompt,
            expected_outcome=expected_outcome,
            final_state=final_state,
            final_text=final_text,
            llm_calls=llm_calls,
            tool_calls_executed=tool_calls_executed,
            schema_retries=schema_retries,
            infra_retries=infra_retries,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            llm_latency_ms=llm_latency_ms,
            total_latency_ms=total_latency_ms,
        )
        return EngineResult(run_log=run_log, steps=steps)
