"""SQLite persistence for run and step traces."""

from __future__ import annotations

import sqlite3
from pathlib import Path

from toolbot.schemas import RunLog, StepLog

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS runs (
    run_id             TEXT PRIMARY KEY,
    batch_id           TEXT NOT NULL,
    case_id            TEXT,
    bucket             TEXT,
    split              TEXT,
    provider           TEXT NOT NULL,
    model_name         TEXT NOT NULL,
    model_digest       TEXT,
    harness_mode       TEXT NOT NULL,
    harness_flags_json TEXT NOT NULL,
    temperature        REAL,
    seed               INTEGER,
    repeat_idx         INTEGER NOT NULL DEFAULT 0,
    prompt_version     TEXT NOT NULL,
    prompt_sha         TEXT NOT NULL,
    git_commit         TEXT,
    git_dirty          INTEGER,
    user_prompt        TEXT NOT NULL,
    expected_outcome   TEXT,
    final_state        TEXT NOT NULL,
    final_text         TEXT,
    outcome_pass       INTEGER,
    model_clean        INTEGER,
    failure_tags_json  TEXT NOT NULL DEFAULT '[]',
    llm_calls          INTEGER,
    tool_calls_executed INTEGER,
    schema_retries     INTEGER,
    infra_retries      INTEGER,
    prompt_tokens      INTEGER,
    completion_tokens  INTEGER,
    llm_latency_ms     INTEGER,
    total_latency_ms   INTEGER,
    created_at         TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    UNIQUE (case_id, provider, model_name, harness_mode, prompt_version, repeat_idx)
);

CREATE TABLE IF NOT EXISTS steps (
    run_id             TEXT NOT NULL,
    step_idx           INTEGER NOT NULL,
    kind               TEXT NOT NULL,
    state_from         TEXT,
    state_to           TEXT,
    raw_model_output   TEXT,
    parsed_action_json TEXT,
    tool_name          TEXT,
    tool_args_json     TEXT,
    tool_status        TEXT,
    tool_output        TEXT,
    error_code         TEXT,
    guard_triggered    TEXT,
    latency_ms         INTEGER,
    prompt_tokens      INTEGER,
    completion_tokens  INTEGER,
    PRIMARY KEY (run_id, step_idx)
);
"""


def init_db(db_path: Path) -> sqlite3.Connection:
    """Open (or create) the SQLite trace database and ensure schema exists."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    conn.executescript(_SCHEMA_SQL)
    conn.commit()
    return conn


def run_exists(
    conn: sqlite3.Connection,
    *,
    case_id: str,
    provider: str,
    model_name: str,
    harness_mode: str,
    prompt_version: str,
    repeat_idx: int = 0,
) -> bool:
    """Return True if a run matching the cache key already exists in runs."""
    row = conn.execute(
        """
        SELECT 1 FROM runs
        WHERE case_id = ?
          AND provider = ?
          AND model_name = ?
          AND harness_mode = ?
          AND prompt_version = ?
          AND repeat_idx = ?
        LIMIT 1
        """,
        (case_id, provider, model_name, harness_mode, prompt_version, repeat_idx),
    ).fetchone()
    return row is not None


def insert_run(conn: sqlite3.Connection, run: RunLog) -> bool:
    """Insert a RunLog using INSERT OR IGNORE. Returns True if inserted."""
    cursor = conn.execute(
        """
        INSERT OR IGNORE INTO runs (
            run_id, batch_id, case_id, bucket, split, provider, model_name,
            model_digest, harness_mode, harness_flags_json, temperature, seed,
            repeat_idx, prompt_version, prompt_sha, git_commit, git_dirty,
            user_prompt, expected_outcome, final_state, final_text,
            outcome_pass, model_clean, failure_tags_json, llm_calls,
            tool_calls_executed, schema_retries, infra_retries,
            prompt_tokens, completion_tokens, llm_latency_ms, total_latency_ms
        ) VALUES (
            :run_id, :batch_id, :case_id, :bucket, :split, :provider, :model_name,
            :model_digest, :harness_mode, :harness_flags_json, :temperature, :seed,
            :repeat_idx, :prompt_version, :prompt_sha, :git_commit, :git_dirty,
            :user_prompt, :expected_outcome, :final_state, :final_text,
            :outcome_pass, :model_clean, :failure_tags_json, :llm_calls,
            :tool_calls_executed, :schema_retries, :infra_retries,
            :prompt_tokens, :completion_tokens, :llm_latency_ms, :total_latency_ms
        )
        """,
        run.model_dump(),
    )
    conn.commit()
    return cursor.rowcount > 0


def insert_steps(conn: sqlite3.Connection, steps: list[StepLog]) -> None:
    """Persist all step rows for a run."""
    if not steps:
        return
    conn.executemany(
        """
        INSERT OR REPLACE INTO steps (
            run_id, step_idx, kind, state_from, state_to, raw_model_output,
            parsed_action_json, tool_name, tool_args_json, tool_status,
            tool_output, error_code, guard_triggered, latency_ms,
            prompt_tokens, completion_tokens
        ) VALUES (
            :run_id, :step_idx, :kind, :state_from, :state_to, :raw_model_output,
            :parsed_action_json, :tool_name, :tool_args_json, :tool_status,
            :tool_output, :error_code, :guard_triggered, :latency_ms,
            :prompt_tokens, :completion_tokens
        )
        """,
        [s.model_dump() for s in steps],
    )
    conn.commit()
