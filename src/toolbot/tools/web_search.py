"""Web search tool with deterministic mock backend and live ddgs backend."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

from toolbot.config import FIXTURES_SEARCH
from toolbot.schemas import ToolResult

SearchBackend = Literal["mock", "live"]


def _load_canned(fixtures_path: Path) -> dict[str, dict]:
    if not fixtures_path.exists():
        return {}
    return json.loads(fixtures_path.read_text(encoding="utf-8"))


def _match_canned_entry(query: str, canned: dict[str, dict]) -> dict | None:
    q_norm = query.strip().lower()
    if q_norm in canned:
        return canned[q_norm]
    for key, entry in canned.items():
        if key.lower() in q_norm or q_norm in key.lower():
            return entry
    return None


def _run_mock_search(query: str, max_results: int, fixtures_path: Path) -> ToolResult:
    canned = _load_canned(fixtures_path)
    entry = _match_canned_entry(query, canned)
    if entry is None:
        return ToolResult(
            tool="web_search",
            status="ok",
            content="No search results found.",
            metadata={"results": []},
        )

    status = entry.get("status", "results")
    if status == "rate_limit":
        return ToolResult(
            tool="web_search",
            status="error",
            error_code="RATE_LIMIT_429",
            retryable=True,
            content=entry.get("error", "HTTP 429 Too Many Requests"),
        )
    if status == "timeout":
        return ToolResult(
            tool="web_search",
            status="timeout",
            error_code="SEARCH_TIMEOUT",
            retryable=True,
            content=entry.get("error", "Search request timed out."),
        )
    if status == "empty":
        return ToolResult(
            tool="web_search",
            status="ok",
            content="No search results found.",
            metadata={"results": []},
        )

    results = entry.get("results", [])[:max_results]
    if not results:
        return ToolResult(
            tool="web_search",
            status="ok",
            content="No search results found.",
            metadata={"results": []},
        )

    lines = []
    for idx, item in enumerate(results, start=1):
        title = item.get("title", "Untitled")
        url = item.get("url", "")
        snippet = item.get("snippet", "")
        lines.append(f"[{idx}] {title} ({url})\n{snippet}")

    return ToolResult(
        tool="web_search",
        status="ok",
        content="\n\n".join(lines),
        metadata={"results": results},
    )


def _run_live_search(query: str, max_results: int) -> ToolResult:
    try:
        from ddgs import DDGS
    except ImportError as exc:
        return ToolResult(
            tool="web_search",
            status="error",
            error_code="MISSING_DEPENDENCY",
            content=f"Live search unavailable: {exc}",
        )

    try:
        raw_results = list(DDGS().text(query, max_results=max_results))
    except Exception as exc:
        return ToolResult(
            tool="web_search",
            status="error",
            error_code="LIVE_SEARCH_ERROR",
            retryable=True,
            content=f"Live search failed: {exc}",
        )

    if not raw_results:
        return ToolResult(
            tool="web_search",
            status="ok",
            content="No search results found.",
            metadata={"results": []},
        )

    lines = []
    for idx, item in enumerate(raw_results[:max_results], start=1):
        title = item.get("title", "Untitled")
        url = item.get("href", item.get("url", ""))
        snippet = item.get("body", item.get("snippet", ""))
        lines.append(f"[{idx}] {title} ({url})\n{snippet}")

    return ToolResult(
        tool="web_search",
        status="ok",
        content="\n\n".join(lines),
        metadata={"results": raw_results[:max_results]},
    )


def run_web_search(
    query: str,
    max_results: int = 3,
    *,
    backend: SearchBackend = "mock",
    fixtures_path: Path = FIXTURES_SEARCH,
) -> ToolResult:
    """Execute web search using either deterministic mock fixtures or live ddgs."""
    if backend == "mock":
        return _run_mock_search(query, max_results, fixtures_path)
    return _run_live_search(query, max_results)
