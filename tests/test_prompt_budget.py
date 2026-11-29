"""Ensure system prompt stays under the 500-token prefill budget."""

from toolbot.agent.prompts import PROMPT_SHA, SYSTEM_PROMPT, estimate_tokens


def test_system_prompt_under_500_tokens() -> None:
    tok_count = estimate_tokens(SYSTEM_PROMPT)
    assert tok_count < 500, f"System prompt too long: {tok_count} tokens (limit 500)"


def test_system_prompt_contains_json_keyword_and_sha() -> None:
    # Groq json_object mode requires the literal word "JSON" in the prompt.
    assert "JSON" in SYSTEM_PROMPT
    assert len(PROMPT_SHA) == 16
