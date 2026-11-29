"""Tests for evals/report.py and evals/runner.py (mock LLM only, no network)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from evals.report import (
    compute_paired_flips,
    compute_variance,
    render_markdown_report,
    update_readme_tables,
    wilson_ci,
)
from evals.runner import run_eval_batch
from toolbot.llm.scripted import ScriptedLLMClient
from toolbot.schemas import RunLog
from toolbot.storage.db import init_db, insert_run


def test_wilson_ci_bounds() -> None:
    lo, hi = wilson_ci(8, 10)
    assert 0.48 <= lo <= 0.50
    assert 0.93 <= hi <= 0.95
    assert wilson_ci(0, 0) == (0.0, 0.0)


def test_report_metrics_and_readme_update(tmp_path: Path) -> None:
    db_path = tmp_path / "traces.db"
    conn = init_db(db_path)

    base = dict(
        batch_id="b1",
        provider="scripted",
        model_name="mock-m",
        harness_flags_json="{}",
        prompt_version="v1.0",
        prompt_sha="abc",
        user_prompt="Prompt",
        expected_outcome="COMPLETE_DIRECT",
    )

    # C01: OFF fails, ON passes -> fixed=1
    insert_run(
        conn,
        RunLog(
            run_id="r1",
            case_id="C01",
            bucket="C",
            split="test",
            harness_mode="off",
            final_state="COMPLETE_TOOL",
            outcome_pass=0,
            model_clean=0,
            failure_tags_json='["OVERCALL"]',
            total_latency_ms=100,
            **base,
        ),
    )
    insert_run(
        conn,
        RunLog(
            run_id="r2",
            case_id="C01",
            bucket="C",
            split="test",
            harness_mode="on",
            final_state="COMPLETE_DIRECT",
            outcome_pass=1,
            model_clean=1,
            failure_tags_json="[]",
            total_latency_ms=80,
            **base,
        ),
    )
    # Repeat 1 on C01 (flips to fail -> variance 1/1)
    insert_run(
        conn,
        RunLog(
            run_id="r3",
            case_id="C01",
            bucket="C",
            split="test",
            harness_mode="on",
            repeat_idx=1,
            final_state="ABORT_SCHEMA",
            outcome_pass=0,
            model_clean=0,
            failure_tags_json='["SCHEMA_FAIL"]',
            total_latency_ms=90,
            **base,
        ),
    )
    conn.close()

    md = render_markdown_report(db_path, split="test")
    assert "Evaluation Summary" in md
    assert "Paired Harness Delta" in md
    assert "OVERCALL=1" in md
    assert "Repeat Variance" in md

    flips = compute_paired_flips(
        [
            {"provider": "scripted", "model_name": "mock-m", "case_id": "C01", "harness_mode": "off", "outcome_pass": 0},
            {"provider": "scripted", "model_name": "mock-m", "case_id": "C01", "harness_mode": "on", "outcome_pass": 1},
        ]
    )
    assert flips["scripted:mock-m"]["fixed"] == 1

    var = compute_variance(db_path, split="test")
    assert var["scripted:mock-m [on]"]["flipped_cases"] == 1

    readme = tmp_path / "README.md"
    readme.write_text("Intro\n<!-- RESULTS:START -->\nold\n<!-- RESULTS:END -->\nOutro\n", encoding="utf-8")
    assert update_readme_tables(readme_path=readme, db_path=db_path, split="test") is True
    updated = readme.read_text(encoding="utf-8")
    assert "Evaluation Summary" in updated
    assert "old" not in updated


def test_runner_caches_and_refuses_off_outside_fixtures(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Refusing OFF mode"):
        run_eval_batch(
            provider="scripted",
            harness_modes=["off"],
            workspace_root=tmp_path,
            db_path=tmp_path / "t.db",
            llm_client=ScriptedLLMClient([]),
        )

    db_path = tmp_path / "t.db"
    llm = ScriptedLLMClient(['{"action": "final_answer", "text": "Canberra"}'])
    stats1 = run_eval_batch(
        provider="scripted",
        harness_modes=["on"],
        case_ids={"C01"},
        db_path=db_path,
        llm_client=llm,
    )
    assert stats1["executed"] == 1
    assert stats1["passed"] == 1

    # Second run hits cache and makes 0 LLM calls
    stats2 = run_eval_batch(
        provider="scripted",
        harness_modes=["on"],
        case_ids={"C01"},
        db_path=db_path,
        llm_client=ScriptedLLMClient([]),
    )
    assert stats2["executed"] == 0
    assert stats2["skipped_cached"] == 1
