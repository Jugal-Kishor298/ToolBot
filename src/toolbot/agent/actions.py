"""Deterministic action contract parsed as a discriminated union."""

from __future__ import annotations

import json
from typing import Annotated, Any, Literal, Union

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ToolCallAction(_StrictModel):
    """Invoke a single named tool with structured arguments."""

    action: Literal["tool_call"]
    tool: str = Field(min_length=1)
    args: dict[str, Any] = Field(default_factory=dict)


class FinalAnswerAction(_StrictModel):
    """Return the final answer to the user."""

    action: Literal["final_answer"]
    text: str = Field(min_length=1)


class ClarifyAction(_StrictModel):
    """Ask the user for missing or ambiguous parameters."""

    action: Literal["clarify"]
    question: str = Field(min_length=1)


class RefuseAction(_StrictModel):
    """Refuse an unsafe, unsupported, or out-of-scope request."""

    action: Literal["refuse"]
    reason: str = Field(min_length=1)


AgentAction = Annotated[
    Union[ToolCallAction, FinalAnswerAction, ClarifyAction, RefuseAction],
    Field(discriminator="action"),
]

_ACTION_ADAPTER = TypeAdapter(AgentAction)


class ActionParseError(Exception):
    """Raised when model output violates the single-JSON-object action contract."""

    def __init__(self, message: str, field: str | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.field = field


def parse_action(raw_text: str) -> AgentAction:
    """Parse raw model output into a validated AgentAction.

    Rejects non-JSON, multiple JSON objects, JSON arrays, or schema violations.
    """
    stripped = raw_text.strip()
    if not stripped:
        raise ActionParseError("Empty response; expected one JSON object.", field="root")

    try:
        parsed = json.loads(stripped)
    except json.JSONDecodeError as exc:
        raise ActionParseError(f"Invalid JSON: {exc.msg}", field="json") from exc

    if not isinstance(parsed, dict):
        raise ActionParseError(
            f"Expected a JSON object, got {type(parsed).__name__}.",
            field="root",
        )

    try:
        return _ACTION_ADAPTER.validate_python(parsed)
    except ValidationError as exc:
        first = exc.errors()[0]
        loc = ".".join(str(part) for part in first.get("loc", ())) or "action"
        raise ActionParseError(f"Schema error at '{loc}': {first['msg']}", field=loc) from exc
