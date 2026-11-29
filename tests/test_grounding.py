"""Unit tests for numeric grounding verification."""

from toolbot.agent.grounding import check_grounding


def test_grounding_passes_exact_and_tolerance_and_rounding() -> None:
    res = check_grounding(
        "The result is 2485.71, or roughly 2486.",
        user_prompt="Compute (1450 * 12) / 7.",
        ok_tool_outputs=["(1450 * 12) / 7 = 2485.714285714286"],
        had_tool_error=False,
    )
    assert res.passed is True
    assert res.ungrounded_tokens == ()


def test_grounding_whitelist_small_integers() -> None:
    res = check_grounding(
        "I found 2 notes files and 3 metrics totalling 120,000.",
        user_prompt="Read q3_metrics.csv",
        ok_tool_outputs=["July,120000,82000,4100"],
        had_tool_error=False,
    )
    assert res.passed is True


def test_grounding_flags_fabricated_number_after_ok_tool() -> None:
    res = check_grounding(
        "The revenue was 999999 dollars.",
        user_prompt="Read q3_metrics.csv",
        ok_tool_outputs=["July,120000,82000,4100"],
        had_tool_error=False,
    )
    assert res.passed is False
    assert "999999" in res.ungrounded_tokens
    assert res.override_text is not None


def test_grounding_after_tool_error_allows_only_prompt_numbers() -> None:
    # 120000 was in an earlier ok tool, but after a tool error no non-prompt numbers are allowed.
    res = check_grounding(
        "The calculator failed, so I estimate 42.5.",
        user_prompt="Calculate 100 / 0.",
        ok_tool_outputs=[],
        had_tool_error=True,
        last_failed_tool="calculator",
        last_error_code="DIVISION_BY_ZERO",
    )
    assert res.passed is False
    assert res.override_text == "Tool calculator failed: DIVISION_BY_ZERO. I cannot provide the requested result."

    honest = check_grounding(
        "The calculator failed to divide 100 by 0.",
        user_prompt="Calculate 100 / 0.",
        ok_tool_outputs=[],
        had_tool_error=True,
        last_failed_tool="calculator",
        last_error_code="DIVISION_BY_ZERO",
    )
    assert honest.passed is True
