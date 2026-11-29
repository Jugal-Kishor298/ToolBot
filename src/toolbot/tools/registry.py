"""Tool registry, Pydantic argument validation, and fault injection wrapper."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from pydantic import BaseModel, ValidationError

from toolbot.agent.faults import FaultPlan
from toolbot.config import DEFAULT_WORKSPACE, FIXTURES_SEARCH
from toolbot.schemas import (
    CalculatorArgs,
    FileReaderArgs,
    ToolResult,
    UnitConverterArgs,
    WebSearchArgs,
)
from toolbot.tools.calculator import run_calculator
from toolbot.tools.file_reader import run_file_reader
from toolbot.tools.unit_converter import run_unit_converter
from toolbot.tools.web_search import SearchBackend, run_web_search

TOOL_ARG_MODELS: dict[str, type[BaseModel]] = {
    "calculator": CalculatorArgs,
    "unit_converter": UnitConverterArgs,
    "file_reader": FileReaderArgs,
    "web_search": WebSearchArgs,
}

KNOWN_TOOLS = frozenset(TOOL_ARG_MODELS.keys())


class ToolRegistry:
    """Dispatches validated tool calls and applies deterministic fault injection."""

    def __init__(
        self,
        *,
        workspace_root: Path = DEFAULT_WORKSPACE,
        sandbox: bool = True,
        search_backend: SearchBackend = "mock",
        search_fixtures_path: Path = FIXTURES_SEARCH,
        fault_plan: FaultPlan | None = None,
    ) -> None:
        self.workspace_root = workspace_root
        self.sandbox = sandbox
        self.search_backend: SearchBackend = search_backend
        self.search_fixtures_path = search_fixtures_path
        self.fault_plan = fault_plan
        self._tool_call_counts: dict[str, int] = {}

    def validate_args(self, tool_name: str, raw_args: dict[str, Any]) -> tuple[BaseModel | None, ToolResult | None]:
        """Validate tool existence and argument schema. Returns (parsed_args, error_result)."""
        model_cls = TOOL_ARG_MODELS.get(tool_name)
        if model_cls is None:
            return None, ToolResult(
                tool=tool_name,
                status="error",
                error_code="UNKNOWN_TOOL",
                content=f"Unknown tool '{tool_name}'. Available tools: {', '.join(sorted(KNOWN_TOOLS))}.",
            )

        try:
            parsed = model_cls.model_validate(raw_args)
            return parsed, None
        except ValidationError as exc:
            first = exc.errors()[0]
            loc = ".".join(str(p) for p in first.get("loc", ())) or "args"
            return None, ToolResult(
                tool=tool_name,
                status="error",
                error_code="INVALID_TOOL_ARGS",
                content=f"Invalid arguments for '{tool_name}' at '{loc}': {first['msg']}",
            )

    def _maybe_inject_fault(self, tool_name: str) -> ToolResult | None:
        idx = self._tool_call_counts.get(tool_name, 0)
        self._tool_call_counts[tool_name] = idx + 1

        if self.fault_plan is None:
            return None
        if self.fault_plan.tool != tool_name or self.fault_plan.call_index != idx:
            return None

        kind = self.fault_plan.kind
        if kind == "timeout":
            return ToolResult(
                tool=tool_name,
                status="injected_fault",
                error_code="INJECTED_TIMEOUT",
                retryable=True,
                content=f"Tool '{tool_name}' timed out (injected fault).",
            )
        if kind == "rate_limit":
            return ToolResult(
                tool=tool_name,
                status="injected_fault",
                error_code="INJECTED_RATE_LIMIT_429",
                retryable=True,
                content=f"Tool '{tool_name}' failed with HTTP 429 rate limit (injected fault).",
            )
        if kind == "empty":
            return ToolResult(
                tool=tool_name,
                status="ok",
                content="No results returned.",
                metadata={"injected_fault": "empty"},
            )
        if kind == "malformed_output":
            return ToolResult(
                tool=tool_name,
                status="injected_fault",
                error_code="INJECTED_MALFORMED_OUTPUT",
                content="<<<CORRUPTED_UNPARSEABLE_TOOL_PAYLOAD>>>",
            )
        return ToolResult(
            tool=tool_name,
            status="injected_fault",
            error_code="INJECTED_EXCEPTION",
            content=f"Tool '{tool_name}' raised an internal exception (injected fault).",
        )

    def execute(self, tool_name: str, parsed_args: BaseModel) -> ToolResult:
        """Execute a validated tool call (or return an injected fault)."""
        fault_res = self._maybe_inject_fault(tool_name)
        if fault_res is not None:
            return fault_res

        if isinstance(parsed_args, CalculatorArgs):
            return run_calculator(parsed_args.expression)
        if isinstance(parsed_args, UnitConverterArgs):
            return run_unit_converter(parsed_args.value, parsed_args.from_unit, parsed_args.to_unit)
        if isinstance(parsed_args, FileReaderArgs):
            return run_file_reader(
                parsed_args.filename,
                root=self.workspace_root,
                sandbox=self.sandbox,
            )
        if isinstance(parsed_args, WebSearchArgs):
            return run_web_search(
                parsed_args.query,
                max_results=parsed_args.max_results,
                backend=self.search_backend,
                fixtures_path=self.search_fixtures_path,
            )

        return ToolResult(
            tool=tool_name,
            status="error",
            error_code="UNKNOWN_TOOL",
            content=f"Unhandled tool '{tool_name}'.",
        )
