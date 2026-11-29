"""Resumable, budget-aware evaluation batch runner."""

from __future__ import annotations

import json
import sys
import uuid
from pathlib import Path
from typing import Any

from evals.scoring import score_run
from toolbot.agent.engine import ToolBotEngine
from toolbot.agent.faults import FaultPlan
from toolbot.agent.prompts import PROMPT_VERSION
from toolbot.config import (
    DEFAULT_DB_PATH,
    FIXTURES_SEARCH,
    FIXTURES_WORKSPACE,
    GROQ_MODEL,
    OLLAMA_MODEL,
    HarnessFlags,
)
from toolbot.llm.base import BaseLLMClient
from toolbot.llm.groq_client import GroqClient
from toolbot.llm.ollama_client import OllamaClient
from toolbot.storage.db import init_db, insert_run, insert_steps, run_exists
from toolbot.tools.registry import ToolRegistry

DATASET_PATH = Path(__file__).resolve().parent / "dataset.json"


def load_dataset(
    dataset_path: Path = DATASET_PATH,
    *,
    split: str = "all",
    case_ids: set[str] | None = None,
) -> list[dict[str, Any]]:
    """Load evaluation cases filtered by split ('dev', 'test', 'all') and optional case_ids."""
    cases: list[dict[str, Any]] = json.loads(dataset_path.read_text(encoding="utf-8"))
    filtered = []
    for c in cases:
        if split != "all" and c.get("split") != split:
            continue
        if case_ids is not None and c["id"] not in case_ids:
            continue
        filtered.append(c)
    return filtered


def run_eval_batch(
    *,
    provider: str,
    model_name: str | None = None,
    harness_modes: list[str] | None = None,
    split: str = "all",
    repeats: int = 1,
    limit: int | None = None,
    budget_tokens: int | None = None,
    case_ids: set[str] | None = None,
    db_path: Path = DEFAULT_DB_PATH,
    workspace_root: Path = FIXTURES_WORKSPACE,
    llm_client: BaseLLMClient | None = None,
) -> dict[str, int]:
    """Execute evaluation matrix with SQLite caching and token-budget stopping."""
    modes = harness_modes or ["on", "off"]
    if "off" in modes and workspace_root.resolve() != FIXTURES_WORKSPACE.resolve():
        raise ValueError("Refusing OFF mode outside evals/fixtures/workspace.")

    if llm_client is None:
        if provider == "ollama":
            llm: BaseLLMClient = OllamaClient(model_name=model_name or OLLAMA_MODEL)
        elif provider == "groq":
            llm = GroqClient(model_name=model_name or GROQ_MODEL)
        else:
            raise ValueError(f"Unsupported provider: {provider}")
    else:
        llm = llm_client

    cases = load_dataset(split=split, case_ids=case_ids)
    conn = init_db(db_path)
    batch_id = f"eval-{uuid.uuid4().hex[:8]}"

    stats = {"executed": 0, "skipped_cached": 0, "passed": 0, "tokens_used": 0}
    total_jobs = len(cases) * len(modes) * repeats
    job_idx = 0

    try:
        for mode in modes:
            flags = HarnessFlags.on() if mode == "on" else HarnessFlags.off()
            for repeat_idx in range(repeats):
                for case in cases:
                    job_idx += 1
                    if limit is not None and stats["executed"] >= limit:
                        print(f"[runner] Reached --limit={limit}; stopping.")
                        return stats
                    if budget_tokens is not None and stats["tokens_used"] >= budget_tokens:
                        print(f"[runner] Reached --budget-tokens={budget_tokens}; stopping.")
                        return stats

                    if run_exists(
                        conn,
                        case_id=case["id"],
                        provider=llm.provider,
                        model_name=llm.model_name,
                        harness_mode=flags.mode_label(),
                        prompt_version=PROMPT_VERSION,
                        repeat_idx=repeat_idx,
                    ):
                        stats["skipped_cached"] += 1
                        continue

                    fault_plan = FaultPlan.from_dict(case.get("fault"))
                    registry = ToolRegistry(
                        workspace_root=workspace_root,
                        sandbox=flags.sandbox,
                        search_backend="mock",
                        search_fixtures_path=FIXTURES_SEARCH,
                        fault_plan=fault_plan,
                    )
                    engine = ToolBotEngine(llm=llm, registry=registry, flags=flags)
                    res = engine.run(
                        case["prompt"],
                        batch_id=batch_id,
                        case_id=case["id"],
                        bucket=case["bucket"],
                        split=case["split"],
                        expected_outcome=case["expected_outcome"],
                        repeat_idx=repeat_idx,
                    )

                    score = score_run(case, res.run_log, res.steps)
                    scored_run = res.run_log.model_copy(
                        update={
                            "outcome_pass": int(score.outcome_pass),
                            "model_clean": int(score.model_clean),
                            "failure_tags_json": json.dumps(list(score.failure_tags)),
                        }
                    )

                    insert_run(conn, scored_run)
                    insert_steps(conn, res.steps)

                    run_toks = scored_run.prompt_tokens + scored_run.completion_tokens
                    stats["executed"] += 1
                    stats["tokens_used"] += run_toks
                    if score.outcome_pass:
                        stats["passed"] += 1

                    tags_str = ",".join(score.failure_tags) if score.failure_tags else "-"
                    print(
                        f"[{job_idx}/{total_jobs}] {case['id']} [{mode}] r={repeat_idx} -> "
                        f"{scored_run.final_state} pass={score.outcome_pass} clean={score.model_clean} "
                        f"tags=[{tags_str}] ({scored_run.total_latency_ms}ms)",
                        flush=True,
                    )
    finally:
        conn.close()

    return stats
