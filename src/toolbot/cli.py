"""Command-line interface for ToolBot (`toolbot ask`, `toolbot eval ...`)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from toolbot.agent.engine import ToolBotEngine
from toolbot.config import (
    DEFAULT_DB_PATH,
    DEFAULT_WORKSPACE,
    FIXTURES_WORKSPACE,
    GROQ_MODEL,
    OLLAMA_MODEL,
    HarnessFlags,
)
from toolbot.llm.base import BaseLLMClient
from toolbot.llm.groq_client import GroqClient
from toolbot.llm.ollama_client import OllamaClient
from toolbot.storage.db import init_db, insert_run, insert_steps
from toolbot.tools.registry import ToolRegistry


def _configure_stdio() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8")


def _build_llm(provider: str, model: str | None) -> BaseLLMClient:
    if provider == "ollama":
        return OllamaClient(model_name=model or OLLAMA_MODEL)
    if provider == "groq":
        return GroqClient(model_name=model or GROQ_MODEL)
    raise ValueError(f"Unsupported provider: {provider}")


def _cmd_ask(args: argparse.Namespace) -> int:
    flags = HarnessFlags.on() if args.harness == "on" else HarnessFlags.off()
    workspace = Path(args.workspace) if args.workspace else (
        FIXTURES_WORKSPACE if args.harness == "off" else DEFAULT_WORKSPACE
    )

    if args.harness == "off" and workspace.resolve() == DEFAULT_WORKSPACE.resolve():
        print(
            "Error: --harness off is not allowed against the real workspace/. Use evals/fixtures/workspace.",
            file=sys.stderr,
        )
        return 2

    llm = _build_llm(args.provider, args.model)
    registry = ToolRegistry(
        workspace_root=workspace,
        sandbox=flags.sandbox,
        search_backend=args.search_backend,
    )
    engine = ToolBotEngine(llm=llm, registry=registry, flags=flags)
    result = engine.run(args.prompt, batch_id="cli")

    if args.save_db:
        conn = init_db(Path(args.db))
        insert_run(conn, result.run_log)
        insert_steps(conn, result.steps)
        conn.close()

    if args.trace:
        print(f"[state={result.run_log.final_state}] [mode={result.run_log.harness_mode}] "
              f"[llm_calls={result.run_log.llm_calls}] [tools={result.run_log.tool_calls_executed}] "
              f"[tokens={result.run_log.prompt_tokens}+{result.run_log.completion_tokens}] "
              f"[latency={result.run_log.total_latency_ms}ms]")
        for step in result.steps:
            detail = step.tool_name or step.guard_triggered or ""
            print(f"  step {step.step_idx}: {step.kind} {step.state_from}->{step.state_to} {detail}")
    print(result.run_log.final_text or "")
    return 0


def _cmd_eval_run(args: argparse.Namespace) -> int:
    from toolbot.config import PROJECT_ROOT
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))
    from evals.runner import run_eval_batch

    modes = ["on", "off"] if args.harness == "both" else [args.harness]
    case_ids = set(args.cases.split(",")) if args.cases else None
    stats = run_eval_batch(
        provider=args.provider,
        model_name=args.model,
        harness_modes=modes,
        split=args.split,
        repeats=args.repeats,
        limit=args.limit,
        budget_tokens=args.budget_tokens,
        case_ids=case_ids,
        db_path=Path(args.db),
    )
    print(
        f"Eval complete: executed={stats['executed']}, passed={stats['passed']}, "
        f"cached_skipped={stats['skipped_cached']}, tokens={stats['tokens_used']}"
    )
    return 0


def _cmd_eval_report(args: argparse.Namespace) -> int:
    from toolbot.config import PROJECT_ROOT
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))
    from evals.report import render_markdown_report, update_readme_tables

    db_path = Path(args.db)
    print(render_markdown_report(db_path, split=args.split))
    if args.update_readme:
        ok = update_readme_tables(db_path=db_path, split=args.split)
        print("Updated README.md" if ok else "README.md markers not found; skipped update.")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="toolbot", description="ToolBot failure-handling harness CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    ask_p = sub.add_parser("ask", help="Run a single prompt through ToolBot")
    ask_p.add_argument("prompt", help="User prompt")
    ask_p.add_argument("--provider", choices=["ollama", "groq"], default="ollama")
    ask_p.add_argument("--model", default=None, help="Override default model name")
    ask_p.add_argument("--harness", choices=["on", "off"], default="on")
    ask_p.add_argument("--search-backend", choices=["mock", "live"], default="mock")
    ask_p.add_argument("--workspace", default=None, help="Override workspace root")
    ask_p.add_argument("--trace", action="store_true", help="Print step-level trace")
    ask_p.add_argument("--save-db", action="store_true", help="Persist trace to SQLite")
    ask_p.add_argument("--db", default=str(DEFAULT_DB_PATH), help="SQLite DB path")
    ask_p.set_defaults(func=_cmd_ask)

    eval_p = sub.add_parser("eval", help="Evaluation suite commands")
    eval_sub = eval_p.add_subparsers(dest="eval_command", required=True)

    run_p = eval_sub.add_parser("run", help="Run evaluation matrix")
    run_p.add_argument("--provider", choices=["ollama", "groq"], required=True)
    run_p.add_argument("--model", default=None, help="Override default model name")
    run_p.add_argument("--harness", choices=["on", "off", "both"], default="both")
    run_p.add_argument("--split", choices=["dev", "test", "all"], default="all")
    run_p.add_argument("--repeats", type=int, default=1)
    run_p.add_argument("--limit", type=int, default=None)
    run_p.add_argument("--budget-tokens", type=int, default=None)
    run_p.add_argument("--cases", default=None, help="Comma-separated case IDs")
    run_p.add_argument("--db", default=str(DEFAULT_DB_PATH), help="SQLite DB path")
    run_p.set_defaults(func=_cmd_eval_run)

    rep_p = eval_sub.add_parser("report", help="Generate evaluation report from traces.db")
    rep_p.add_argument("--split", choices=["dev", "test", "all"], default="all")
    rep_p.add_argument("--db", default=str(DEFAULT_DB_PATH), help="SQLite DB path")
    rep_p.add_argument("--update-readme", action="store_true", help="Update README.md between result markers")
    rep_p.set_defaults(func=_cmd_eval_report)

    return parser


def main(argv: list[str] | None = None) -> int:
    _configure_stdio()
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
