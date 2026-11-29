"""Deterministic per-case fault injection plan."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

FaultKind = Literal["timeout", "exception", "rate_limit", "empty", "malformed_output"]


@dataclass(frozen=True)
class FaultPlan:
    """Injects a deterministic fault on a specific tool and 0-based call_index."""

    tool: str
    call_index: int = 0
    kind: FaultKind = "exception"

    @classmethod
    def from_dict(cls, data: dict | None) -> FaultPlan | None:
        """Construct a FaultPlan from a dataset JSON dict, or return None."""
        if data is None:
            return None
        return cls(
            tool=str(data["tool"]),
            call_index=int(data.get("call_index", 0)),
            kind=data["kind"],
        )
