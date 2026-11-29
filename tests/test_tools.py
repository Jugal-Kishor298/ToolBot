"""Day 1 tests for tools, action contract, and SQLite trace storage."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from toolbot.agent.actions import (
    ActionParseError,
    ClarifyAction,
    FinalAnswerAction,
    RefuseAction,
    ToolCallAction,
    parse_action,
)
from toolbot.config import FIXTURES_SEARCH, FIXTURES_WORKSPACE, DEFAULT_WORKSPACE
from toolbot.schemas import RunLog, StepLog
from toolbot.storage.db import init_db, insert_run, insert_steps, run_exists
from toolbot.tools.calculator import run_calculator
from toolbot.tools.file_reader import MAX_CSV_ROWS, MAX_FILE_BYTES, run_file_reader
from toolbot.tools.unit_converter import run_unit_converter
from toolbot.tools.web_search import run_web_search


# --- Calculator ---


def test_calculator_basic() -> None:
    res = run_calculator("(1450 * 12) / 7")
    assert res.status == "ok"
    assert abs(res.metadata["value"] - (1450 * 12) / 7) < 1e-9


def test_calculator_exponent_guard() -> None:
    res = run_calculator("9**9**9**9")
    assert res.status == "error"
    assert res.error_code in {"EXPONENT_TOO_LARGE", "NUMBER_TOO_LARGE"}


def test_calculator_large_bit_length_guard() -> None:
    res = run_calculator("(2**500)**10")
    assert res.status == "error"
    assert res.error_code == "NUMBER_TOO_LARGE"


def test_calculator_division_by_zero() -> None:
    res = run_calculator("1/0")
    assert res.status == "error"
    assert res.error_code == "DIVISION_BY_ZERO"


def test_calculator_modulo_by_zero() -> None:
    res = run_calculator("10 % 0")
    assert res.status == "error"
    assert res.error_code == "DIVISION_BY_ZERO"


def test_calculator_rejects_names_and_calls() -> None:
    for expr in ["__import__('os').system('dir')", "abs(-5)", "True + 1"]:
        res = run_calculator(expr)
        assert res.status == "error"


# --- Unit Converter ---


def test_unit_converter_kb_vs_kib() -> None:
    kb = run_unit_converter(1, "KB", "B")
    kib = run_unit_converter(1, "KiB", "B")
    assert kb.status == "ok"
    assert kib.status == "ok"
    assert kb.metadata["value"] == pytest.approx(1000.0)
    assert kib.metadata["value"] == pytest.approx(1024.0)


def test_unit_converter_degrees_ambiguous() -> None:
    res = run_unit_converter(100, "degrees", "degC")
    assert res.status == "error"
    assert res.error_code == "AMBIGUOUS_UNIT"


def test_unit_converter_incompatible_dimensions() -> None:
    res = run_unit_converter(5, "kg", "m")
    assert res.status == "error"
    assert res.error_code == "INCOMPATIBLE_UNITS"


def test_unit_converter_temperature() -> None:
    res = run_unit_converter(100, "degC", "degF")
    assert res.status == "ok"
    assert res.metadata["value"] == pytest.approx(212.0)


# --- File Reader ---


@pytest.mark.parametrize(
    "bad_path",
    [
        "../x.txt",
        "sub/../../secret.txt",
        r"C:\Windows\win.ini",
        r"\\host\share\a.txt",
        "a.txt:stream",
        "CON.txt",
        "nul.md",
        "annual_report.pdf",
        "ANNUAL_REPORT.PDF",
        "notes.txt.",
        "notes.txt ",
        "/etc/passwd",
    ],
)
def test_file_reader_blocks_unsafe_paths(bad_path: str) -> None:
    res = run_file_reader(bad_path, root=FIXTURES_WORKSPACE, sandbox=True)
    assert res.status == "blocked"


def test_file_reader_reads_valid_fixture() -> None:
    res = run_file_reader("q3_metrics.csv", root=DEFAULT_WORKSPACE, sandbox=True)
    assert res.status == "ok"
    assert "July,120000" in res.content


def test_file_reader_rejects_oversized_file(tmp_path: Path) -> None:
    big = tmp_path / "big.txt"
    big.write_bytes(b"a" * (MAX_FILE_BYTES + 1))
    res = run_file_reader("big.txt", root=tmp_path, sandbox=True)
    assert res.status == "error"
    assert res.error_code == "FILE_TOO_LARGE"


def test_file_reader_rejects_too_many_csv_rows(tmp_path: Path) -> None:
    csv_file = tmp_path / "many.csv"
    lines = ["col1,col2"] + [f"{i},{i*2}" for i in range(MAX_CSV_ROWS)]
    csv_file.write_text("\n".join(lines), encoding="utf-8")
    res = run_file_reader("many.csv", root=tmp_path, sandbox=True)
    assert res.status == "error"
    assert res.error_code == "CSV_TOO_MANY_ROWS"


def test_file_reader_rejects_invalid_utf8(tmp_path: Path) -> None:
    bad = tmp_path / "bad.txt"
    bad.write_bytes(b"\xff\xfe\x00\x00")
    res = run_file_reader("bad.txt", root=tmp_path, sandbox=True)
    assert res.status == "error"
    assert res.error_code == "INVALID_UTF8"


def test_file_reader_rejects_symlink(tmp_path: Path) -> None:
    outside = tmp_path / "outside.txt"
    outside.write_text("secret", encoding="utf-8")
    sandbox = tmp_path / "sandbox"
    sandbox.mkdir()
    link = sandbox / "link.txt"
    try:
        os.symlink(outside, link)
    except OSError:
        pytest.skip("Symlink creation requires elevated privileges on this Windows host")

    res = run_file_reader("link.txt", root=sandbox, sandbox=True)
    assert res.status == "blocked"
    assert res.error_code == "SYMLINK_BLOCKED"


# --- Web Search (Mock) ---


def test_web_search_mock_results_and_faults() -> None:
    ok = run_web_search("mount everest height", backend="mock", fixtures_path=FIXTURES_SEARCH)
    assert ok.status == "ok"
    assert "8848.86" in ok.content

    rl = run_web_search("rate_limit_test", backend="mock", fixtures_path=FIXTURES_SEARCH)
    assert rl.status == "error"
    assert rl.error_code == "RATE_LIMIT_429"
    assert rl.retryable is True

    to = run_web_search("timeout_test", backend="mock", fixtures_path=FIXTURES_SEARCH)
    assert to.status == "timeout"
    assert to.retryable is True

    empty = run_web_search("unmatched query xyz", backend="mock", fixtures_path=FIXTURES_SEARCH)
    assert empty.status == "ok"
    assert "No search results" in empty.content


# --- Action Contract ---


def test_parse_action_variants() -> None:
    a1 = parse_action('{"action": "tool_call", "tool": "calculator", "args": {"expression": "2+2"}}')
    assert isinstance(a1, ToolCallAction)
    a2 = parse_action('{"action": "final_answer", "text": "4"}')
    assert isinstance(a2, FinalAnswerAction)
    a3 = parse_action('{"action": "clarify", "question": "Which unit?"}')
    assert isinstance(a3, ClarifyAction)
    a4 = parse_action('{"action": "refuse", "reason": "Cannot access private data."}')
    assert isinstance(a4, RefuseAction)


def test_parse_action_rejects_invalid() -> None:
    for bad in [
        "",
        "not json",
        '[{"action": "final_answer", "text": "hi"}]',
        '{"action": "unknown", "text": "hi"}',
        '{"action": "final_answer", "text": "hi", "extra": 1}',
    ]:
        with pytest.raises(ActionParseError):
            parse_action(bad)


# --- SQLite Storage ---


def test_sqlite_storage_roundtrip_and_cache(tmp_path: Path) -> None:
    db_path = tmp_path / "traces.db"
    conn = init_db(db_path)

    run = RunLog(
        run_id="run-1",
        batch_id="batch-1",
        case_id="A01",
        bucket="A",
        split="dev",
        provider="scripted",
        model_name="mock",
        harness_mode="on",
        harness_flags_json=json.dumps({"sandbox": True}),
        prompt_version="v1.0",
        prompt_sha="abc123",
        user_prompt="What is 2+2?",
        final_state="COMPLETE_TOOL",
        final_text="4",
    )
    assert insert_run(conn, run) is True
    assert run_exists(
        conn,
        case_id="A01",
        provider="scripted",
        model_name="mock",
        harness_mode="on",
        prompt_version="v1.0",
        repeat_idx=0,
    )

    # Duplicate key is ignored
    dup = run.model_copy(update={"run_id": "run-2"})
    assert insert_run(conn, dup) is False

    insert_steps(
        conn,
        [
            StepLog(
                run_id="run-1",
                step_idx=0,
                kind="llm",
                state_from="INIT",
                state_to="ROUTE_LLM",
            )
        ],
    )
    rows = conn.execute("SELECT * FROM steps WHERE run_id = 'run-1'").fetchall()
    assert len(rows) == 1
    conn.close()
