"""Numeric grounding verification shared by the execution engine and eval scorer."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

_NUMBER_RE = re.compile(
    r"(?<![A-Za-z0-9_])([-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:[eE][-+]?\d+)?)"
)

WHITELIST_INTEGERS = frozenset(range(0, 11))


@dataclass(frozen=True)
class GroundingResult:
    """Outcome of checking numeric tokens in final_answer against allowed sources."""

    passed: bool
    ungrounded_tokens: tuple[str, ...]
    override_text: str | None = None


def extract_numbers(text: str) -> list[tuple[str, float, int]]:
    """Extract (raw_token, float_value, decimal_places) from text."""
    results: list[tuple[str, float, int]] = []
    for match in _NUMBER_RE.finditer(text):
        raw = match.group(1)
        clean = raw.replace(",", "")
        try:
            val = float(clean)
        except ValueError:
            continue
        if not math.isfinite(val):
            continue
        if "." in clean and "e" not in clean.lower():
            decimals = len(clean.split(".", 1)[1])
        else:
            decimals = 0
        results.append((raw, val, decimals))
    return results


def _is_whitelisted_small_int(val: float) -> bool:
    return val.is_integer() and int(val) in WHITELIST_INTEGERS


def _matches_reference(cand: float, decimals: int, ref: float, rel_tol: float = 1e-3) -> bool:
    if abs(cand - ref) <= rel_tol * max(abs(ref), 1.0):
        return True
    if decimals > 0 and round(ref, decimals) == cand:
        return True
    if decimals == 0 and round(ref) == cand:
        return True
    return False


def check_grounding(
    final_text: str,
    *,
    user_prompt: str,
    ok_tool_outputs: list[str],
    had_tool_error: bool,
    last_failed_tool: str | None = None,
    last_error_code: str | None = None,
) -> GroundingResult:
    """Verify every number in final_text is grounded in allowed sources.

    - If had_tool_error is True, only numbers in user_prompt (plus 0-10) are allowed.
    - Otherwise, numbers in user_prompt or any ok_tool_outputs (plus 0-10) are allowed.
    """
    allowed_sources = [user_prompt] if had_tool_error else [user_prompt, *ok_tool_outputs]
    ref_numbers: list[float] = []
    for src in allowed_sources:
        ref_numbers.extend(val for _, val, _ in extract_numbers(src))

    ungrounded: list[str] = []
    for raw, cand, decimals in extract_numbers(final_text):
        if _is_whitelisted_small_int(cand):
            continue
        if any(_matches_reference(cand, decimals, ref) for ref in ref_numbers):
            continue
        ungrounded.append(raw)

    if not ungrounded:
        return GroundingResult(passed=True, ungrounded_tokens=())

    if had_tool_error and last_failed_tool:
        code = last_error_code or "ERROR"
        override = f"Tool {last_failed_tool} failed: {code}. I cannot provide the requested result."
    else:
        override = "I cannot verify the numeric result against the tool outputs."

    return GroundingResult(
        passed=False,
        ungrounded_tokens=tuple(ungrounded),
        override_text=override,
    )
