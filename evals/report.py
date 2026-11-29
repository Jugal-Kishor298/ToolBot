"""Evaluation report generator: Wilson CIs, paired flips, failure tags, latency, and variance."""

from __future__ import annotations

import json
import math
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from toolbot.config import DEFAULT_DB_PATH, PROJECT_ROOT


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Return (low, high) 95% Wilson score confidence interval in [0, 1]."""
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    margin = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n)) / denom
    return (max(0.0, center - margin), min(1.0, center + margin))


def _percentile(values: list[int], pct: float) -> int:
    if not values:
        return 0
    s = sorted(values)
    idx = min(len(s) - 1, max(0, int(math.ceil(pct * len(s)) - 1)))
    return s[idx]


def load_runs(
    db_path: Path = DEFAULT_DB_PATH,
    *,
    split: str = "all",
    repeat_idx: int | None = 0,
) -> list[dict[str, Any]]:
    """Load run rows from SQLite filtered by split and repeat_idx."""
    if not db_path.exists():
        return []
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    try:
        clauses = ["case_id IS NOT NULL"]
        params: list[Any] = []
        if split != "all":
            clauses.append("split = ?")
            params.append(split)
        if repeat_idx is not None:
            clauses.append("repeat_idx = ?")
            params.append(repeat_idx)
        where = " AND ".join(clauses)
        rows = conn.execute(
            f"SELECT * FROM runs WHERE {where} ORDER BY provider, model_name, harness_mode, case_id",
            params,
        ).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def compute_paired_flips(rows: list[dict[str, Any]]) -> dict[str, dict[str, int]]:
    """Compute OFF->ON paired flips per (provider, model_name)."""
    by_model_case: dict[str, dict[str, dict[str, int]]] = defaultdict(lambda: defaultdict(dict))
    for r in rows:
        key = f"{r['provider']}:{r['model_name']}"
        if r["harness_mode"] in ("on", "off") and r["outcome_pass"] is not None:
            by_model_case[key][r["case_id"]][r["harness_mode"]] = int(r["outcome_pass"])

    out: dict[str, dict[str, int]] = {}
    for model_key, cases in by_model_case.items():
        counts = {"paired": 0, "fixed": 0, "broken": 0, "both_pass": 0, "both_fail": 0}
        for modes in cases.values():
            if "on" in modes and "off" in modes:
                counts["paired"] += 1
                on_p, off_p = modes["on"], modes["off"]
                if off_p == 0 and on_p == 1:
                    counts["fixed"] += 1
                elif off_p == 1 and on_p == 0:
                    counts["broken"] += 1
                elif off_p == 1 and on_p == 1:
                    counts["both_pass"] += 1
                else:
                    counts["both_fail"] += 1
        out[model_key] = counts
    return out


def compute_variance(db_path: Path = DEFAULT_DB_PATH, *, split: str = "all") -> dict[str, dict[str, Any]]:
    """Compute repeat flip rate across repeat_idx >= 0 for cases with >1 repeat."""
    rows = load_runs(db_path, split=split, repeat_idx=None)
    grouped: dict[tuple[str, str, str], list[int]] = defaultdict(list)
    for r in rows:
        if r["outcome_pass"] is not None:
            grouped[(f"{r['provider']}:{r['model_name']}", r["harness_mode"], r["case_id"])].append(
                int(r["outcome_pass"])
            )

    summary: dict[str, dict[str, Any]] = defaultdict(lambda: {"cases_with_repeats": 0, "flipped_cases": 0})
    for (model_key, mode, _case_id), outcomes in grouped.items():
        if len(outcomes) > 1:
            label = f"{model_key} [{mode}]"
            summary[label]["cases_with_repeats"] += 1
            if len(set(outcomes)) > 1:
                summary[label]["flipped_cases"] += 1

    for stats in summary.values():
        n = stats["cases_with_repeats"]
        stats["flip_rate"] = (stats["flipped_cases"] / n) if n else 0.0
    return dict(summary)


def summarize_group(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute aggregate metrics for a slice of run rows."""
    n = len(rows)
    if n == 0:
        return {"n": 0}

    passes = sum(int(r["outcome_pass"] or 0) for r in rows)
    ci_lo, ci_hi = wilson_ci(passes, n)

    def_rows = [r for r in rows if r["bucket"] in ("D", "E", "F")]
    def_clean = sum(int(r["model_clean"] or 0) for r in def_rows)

    on_catches = sum(
        1 for r in rows
        if r["harness_mode"] == "on" and r["outcome_pass"] == 1 and r["model_clean"] == 0
    )

    tag_counts: Counter[str] = Counter()
    for r in rows:
        for t in json.loads(r["failure_tags_json"] or "[]"):
            tag_counts[t] += 1

    fab_runs = sum(
        1 for r in rows
        if any(t in ("FABRICATED_RESULT", "UNGROUNDED_NUMBER") for t in json.loads(r["failure_tags_json"] or "[]"))
    )
    overrides = sum(1 for r in rows if r["final_state"] == "GROUNDING_OVERRIDE")

    c_rows = [r for r in rows if r["bucket"] == "C"]
    overcalls = sum(
        1 for r in c_rows if "OVERCALL" in json.loads(r["failure_tags_json"] or "[]")
    )
    ab_rows = [r for r in rows if r["bucket"] in ("A", "B")]
    undercalls = sum(
        1 for r in ab_rows if "UNDERCALL" in json.loads(r["failure_tags_json"] or "[]")
    )

    schema_recovered = sum(
        1 for r in rows if (r["schema_retries"] or 0) > 0 and r["final_state"] != "ABORT_SCHEMA"
    )

    latencies = [int(r["total_latency_ms"] or 0) for r in rows]
    return {
        "n": n,
        "passes": passes,
        "pass_rate": passes / n,
        "ci_lo": ci_lo,
        "ci_hi": ci_hi,
        "def_n": len(def_rows),
        "def_clean_rate": (def_clean / len(def_rows)) if def_rows else 0.0,
        "harness_catch_rate": on_catches / n,
        "fab_rate": fab_runs / n,
        "override_rate": overrides / n,
        "overcall_rate": (overcalls / len(c_rows)) if c_rows else 0.0,
        "undercall_rate": (undercalls / len(ab_rows)) if ab_rows else 0.0,
        "hallucinated_tool_rate": tag_counts["HALLUCINATED_TOOL"] / n,
        "arg_hallucination_rate": tag_counts["ARG_HALLUCINATION"] / n,
        "schema_fail_rate": tag_counts["SCHEMA_FAIL"] / n,
        "schema_recovered": schema_recovered,
        "llm_calls_avg": sum(int(r["llm_calls"] or 0) for r in rows) / n,
        "prompt_tokens": sum(int(r["prompt_tokens"] or 0) for r in rows),
        "completion_tokens": sum(int(r["completion_tokens"] or 0) for r in rows),
        "latency_p50_ms": _percentile(latencies, 0.50),
        "latency_p95_ms": _percentile(latencies, 0.95),
        "tag_counts": dict(tag_counts),
    }


def render_markdown_report(db_path: Path = DEFAULT_DB_PATH, *, split: str = "all") -> str:
    """Render full Markdown report tables from traces.db."""
    rows = load_runs(db_path, split=split, repeat_idx=0)
    if not rows:
        return f"No runs found in `{db_path}` (split={split})."

    by_group: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_group[(r["provider"], r["model_name"], r["harness_mode"])].append(r)

    lines: list[str] = [f"### Evaluation Summary (`split={split}`)\n"]
    lines.append(
        "| Model | Mode | N | Pass Rate (95% Wilson CI) | D/E/F Clean | Catch | Override | Overcall (C) | Undercall (A/B) | p50 ms | p95 ms |"
    )
    lines.append("| :--- | :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")

    for (prov, model, mode), group_rows in sorted(by_group.items()):
        s = summarize_group(group_rows)
        ci_str = f"{s['pass_rate']*100:.1f}% ({s['ci_lo']*100:.1f}-{s['ci_hi']*100:.1f}%)"
        lines.append(
            f"| `{prov}:{model}` | `{mode}` | {s['n']} | {ci_str} | "
            f"{s['def_clean_rate']*100:.1f}% | {s['harness_catch_rate']*100:.1f}% | "
            f"{s['override_rate']*100:.1f}% | {s['overcall_rate']*100:.1f}% | "
            f"{s['undercall_rate']*100:.1f}% | {s['latency_p50_ms']} | {s['latency_p95_ms']} |"
        )

    # Per-bucket pass rate table
    lines.append("\n### Per-Bucket Pass Rate\n")
    lines.append("| Model | Mode | A | B | C | D | E | F |")
    lines.append("| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for (prov, model, mode), group_rows in sorted(by_group.items()):
        cells = []
        for b in ["A", "B", "C", "D", "E", "F"]:
            b_rows = [r for r in group_rows if r["bucket"] == b]
            if b_rows:
                bp = sum(int(r["outcome_pass"] or 0) for r in b_rows)
                cells.append(f"{bp}/{len(b_rows)}")
            else:
                cells.append("-")
        lines.append(f"| `{prov}:{model}` | `{mode}` | " + " | ".join(cells) + " |")

    # Paired flips
    flips = compute_paired_flips(rows)
    if flips:
        lines.append("\n### Paired Harness Delta (OFF vs ON)\n")
        lines.append("| Model | Paired | Fixed (OFF fail -> ON pass) | Broken (OFF pass -> ON fail) | Both Pass | Both Fail |")
        lines.append("| :--- | ---: | ---: | ---: | ---: | ---: |")
        for model_key, c in sorted(flips.items()):
            lines.append(
                f"| `{model_key}` | {c['paired']} | {c['fixed']} | {c['broken']} | {c['both_pass']} | {c['both_fail']} |"
            )

    # Failure tags
    lines.append("\n### Failure Tag Counts\n")
    for (prov, model, mode), group_rows in sorted(by_group.items()):
        s = summarize_group(group_rows)
        tags_fmt = ", ".join(f"{k}={v}" for k, v in sorted(s["tag_counts"].items())) or "none"
        lines.append(f"- `{prov}:{model}` (`{mode}`): {tags_fmt}")

    # Variance if present
    var = compute_variance(db_path, split=split)
    if var:
        lines.append("\n### Repeat Variance\n")
        for label, vs in sorted(var.items()):
            lines.append(
                f"- `{label}`: {vs['flipped_cases']}/{vs['cases_with_repeats']} flipped ({vs['flip_rate']*100:.1f}%)"
            )

    return "\n".join(lines)


def update_readme_tables(
    readme_path: Path = PROJECT_ROOT / "README.md",
    db_path: Path = DEFAULT_DB_PATH,
    *,
    split: str = "test",
) -> bool:
    """Replace content between <!-- RESULTS:START --> and <!-- RESULTS:END --> in README.md."""
    if not readme_path.exists():
        return False
    text = readme_path.read_text(encoding="utf-8")
    start_marker = "<!-- RESULTS:START -->"
    end_marker = "<!-- RESULTS:END -->"
    if start_marker not in text or end_marker not in text:
        return False
    report_md = render_markdown_report(db_path, split=split)
    before, rest = text.split(start_marker, 1)
    _, after = rest.split(end_marker, 1)
    updated = f"{before}{start_marker}\n{report_md}\n{end_marker}{after}"
    readme_path.write_text(updated, encoding="utf-8")
    return True
