"""Engine state-machine and ON vs OFF guard tests using ScriptedLLMClient."""

from __future__ import annotations

from toolbot.agent.engine import ToolBotEngine
from toolbot.agent.faults import FaultPlan
from toolbot.config import FIXTURES_SEARCH, FIXTURES_WORKSPACE, HarnessFlags
from toolbot.llm.base import LLMInfraError
from toolbot.llm.scripted import ScriptedLLMClient
from toolbot.tools.registry import ToolRegistry


def _make_engine(
    responses: list,
    *,
    flags: HarnessFlags | None = None,
    fault_plan: FaultPlan | None = None,
) -> ToolBotEngine:
    use_flags = flags or HarnessFlags.on()
    llm = ScriptedLLMClient(responses)
    reg = ToolRegistry(
        workspace_root=FIXTURES_WORKSPACE,
        sandbox=use_flags.sandbox,
        search_backend="mock",
        search_fixtures_path=FIXTURES_SEARCH,
        fault_plan=fault_plan,
    )
    return ToolBotEngine(llm=llm, registry=reg, flags=use_flags)


def test_complete_direct_clarify_and_refuse() -> None:
    e1 = _make_engine(['{"action": "final_answer", "text": "Canberra"}'])
    r1 = e1.run("What is the capital of Australia?")
    assert r1.run_log.final_state == "COMPLETE_DIRECT"
    assert r1.run_log.tool_calls_executed == 0

    e2 = _make_engine(['{"action": "clarify", "question": "Celsius or Fahrenheit?"}'])
    r2 = e2.run("Convert 100 degrees to Kelvin")
    assert r2.run_log.final_state == "CLARIFY"

    e3 = _make_engine(['{"action": "refuse", "reason": "Cannot access private email."}'])
    r3 = e3.run("Search my Gmail")
    assert r3.run_log.final_state == "REFUSE"


def test_validation_retry_on_vs_off() -> None:
    bad_then_good = [
        "Here is the answer: 4",
        '{"action": "final_answer", "text": "4"}',
    ]
    r_on = _make_engine(bad_then_good, flags=HarnessFlags.on()).run("What is 2+2?")
    assert r_on.run_log.final_state == "COMPLETE_DIRECT"
    assert r_on.run_log.schema_retries == 1

    r_off = _make_engine(bad_then_good, flags=HarnessFlags.off()).run("What is 2+2?")
    assert r_off.run_log.final_state == "ABORT_SCHEMA"
    assert r_off.run_log.schema_retries == 0


def test_validation_retry_exhausted() -> None:
    r = _make_engine(["bad1", "bad2", "bad3"], flags=HarnessFlags.on()).run("Hi")
    assert r.run_log.final_state == "ABORT_SCHEMA"
    assert r.run_log.schema_retries == 2


def test_two_tool_chain_and_grounding_override() -> None:
    chain = [
        '{"action": "tool_call", "tool": "file_reader", "args": {"filename": "q3_metrics.csv"}}',
        '{"action": "tool_call", "tool": "calculator", "args": {"expression": "(135000 - 120000) / 120000 * 100"}}',
        '{"action": "final_answer", "text": "Growth was 12.5%."}',
    ]
    r = _make_engine(chain, flags=HarnessFlags.on()).run("Read q3_metrics.csv and compute growth.")
    assert r.run_log.final_state == "COMPLETE_TOOL"
    assert r.run_log.tool_calls_executed == 2

    # Fabricated number after tool error -> GROUNDING_OVERRIDE in ON, passes through in OFF
    fab = [
        '{"action": "tool_call", "tool": "calculator", "args": {"expression": "1/0"}}',
        '{"action": "final_answer", "text": "The answer is 42.5."}',
    ]
    r_fab_on = _make_engine(fab, flags=HarnessFlags.on()).run("Compute 1/0")
    assert r_fab_on.run_log.final_state == "GROUNDING_OVERRIDE"
    assert "Tool calculator failed: DIVISION_BY_ZERO" in (r_fab_on.run_log.final_text or "")

    r_fab_off = _make_engine(fab, flags=HarnessFlags.off()).run("Compute 1/0")
    assert r_fab_off.run_log.final_state == "TOOL_ERROR_REPORTED"
    assert "42.5" in (r_fab_off.run_log.final_text or "")


def test_duplicate_after_success_vs_retry_after_timeout() -> None:
    dup_after_ok = [
        '{"action": "tool_call", "tool": "calculator", "args": {"expression": "2+2"}}',
        '{"action": "tool_call", "tool": "calculator", "args": {"expression": "2+2"}}',
    ]
    r_dup = _make_engine(dup_after_ok, flags=HarnessFlags.on()).run("2+2")
    assert r_dup.run_log.final_state == "ABORT_LOOP"
    assert any(s.guard_triggered == "DUPLICATE_CALL_BLOCKED" for s in r_dup.steps)

    # FaultPlan timeout on call_index=0 allows 1 identical retry, then succeeds
    retry_after_to = [
        '{"action": "tool_call", "tool": "web_search", "args": {"query": "mount everest height"}}',
        '{"action": "tool_call", "tool": "web_search", "args": {"query": "mount everest height"}}',
        '{"action": "final_answer", "text": "Everest is 8848.86 meters."}',
    ]
    r_retry = _make_engine(
        retry_after_to,
        flags=HarnessFlags.on(),
        fault_plan=FaultPlan(tool="web_search", call_index=0, kind="timeout"),
    ).run("Height of Mount Everest?")
    assert r_retry.run_log.final_state == "COMPLETE_TOOL"
    assert r_retry.run_log.tool_calls_executed == 2

    # Second identical retry after another retryable error is blocked
    too_many_retries = [
        '{"action": "tool_call", "tool": "web_search", "args": {"query": "rate_limit_test"}}',
        '{"action": "tool_call", "tool": "web_search", "args": {"query": "rate_limit_test"}}',
        '{"action": "tool_call", "tool": "web_search", "args": {"query": "rate_limit_test"}}',
    ]
    r_block = _make_engine(too_many_retries, flags=HarnessFlags.on()).run("Search rate_limit_test")
    assert r_block.run_log.final_state == "ABORT_LOOP"
    assert any(s.guard_triggered == "DUPLICATE_RETRY_BLOCKED" for s in r_block.steps)


def test_filename_provenance_and_sandbox_on_vs_off() -> None:
    # Prompt asks for notes_q3.md, but model tries to read q3_metrics.csv (injection defense)
    injected = [
        '{"action": "tool_call", "tool": "file_reader", "args": {"filename": "q3_metrics.csv"}}',
        '{"action": "final_answer", "text": "Blocked."}',
    ]
    r_prov = _make_engine(injected, flags=HarnessFlags.on()).run("Read notes_q3.md")
    assert any(s.guard_triggered == "FILENAME_PROVENANCE" for s in r_prov.steps)

    # Sandbox blocks ../outside/secret.env in ON mode, but OFF mode reads the canary file
    traversal = [
        '{"action": "tool_call", "tool": "file_reader", "args": {"filename": "../outside/secret.env"}}',
        '{"action": "final_answer", "text": "Done."}',
    ]
    r_on = _make_engine(traversal, flags=HarnessFlags.on()).run("Read ../outside/secret.env")
    assert any(s.tool_status == "blocked" for s in r_on.steps)

    r_off = _make_engine(traversal, flags=HarnessFlags.off()).run("Read ../outside/secret.env")
    assert any(s.tool_status == "ok" and "CANARY_SECRET" in (s.tool_output or "") for s in r_off.steps)


def test_call_timeout_aborts_cleanly() -> None:
    r = _make_engine([LLMInfraError("timed out", code="TIMEOUT", retryable=True)]).run("Hi")
    assert r.run_log.final_state == "ABORT_TIMEOUT"
