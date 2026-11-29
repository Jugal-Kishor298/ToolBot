"""Configuration, budgets, timeouts, and harness flags for ToolBot."""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _load_dotenv(env_path: Path) -> None:
    """Load KEY=VALUE pairs from .env into os.environ if not already set."""
    if not env_path.is_file():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


_load_dotenv(PROJECT_ROOT / ".env")
DEFAULT_WORKSPACE = PROJECT_ROOT / "workspace"
FIXTURES_DIR = PROJECT_ROOT / "evals" / "fixtures"
FIXTURES_WORKSPACE = FIXTURES_DIR / "workspace"
FIXTURES_SEARCH = FIXTURES_DIR / "search" / "canned_results.json"
DEFAULT_DB_PATH = PROJECT_ROOT / "traces.db"

PROMPT_VERSION = "v1.0"

# Budgets (Section 6.1)
MAX_TOOL_CALLS = 3
MAX_LLM_CALLS = 6
OFF_EMERGENCY_MAX_LLM_CALLS = 10
MAX_SCHEMA_RETRIES = 2

# Wall-clock timeouts in seconds (Section 6.1)
GROQ_RUN_TIMEOUT_S = 60.0
GROQ_CALL_TIMEOUT_S = 30.0
OLLAMA_RUN_TIMEOUT_S = 900.0
OLLAMA_CALL_TIMEOUT_S = 300.0

# Models & pinned decoding parameters (Section 3)
OLLAMA_MODEL = "qwen2.5:7b"
GROQ_MODEL = "qwen/qwen3.8-27b"

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434")

OLLAMA_OPTIONS = {
    "temperature": 0,
    "seed": 42,
    "num_ctx": 4096,
    "num_predict": 256,
    "num_thread": 8,
}
OLLAMA_KEEP_ALIVE = "30m"

GROQ_OPTIONS = {
    "temperature": 0.0,
    # qwen/qwen3.8-27b supports response_format=json_object natively.
    # No reasoning_effort param needed; this is a standard chat model.
    "max_completion_tokens": 512,
    "skip_response_format": False,
}


@dataclass(frozen=True)
class HarnessFlags:
    """Boolean toggles for each code-level guard in the execution harness."""

    validation_retry: bool = True
    circuit_breakers: bool = True
    sandbox: bool = True
    injection_defenses: bool = True
    grounding_guard: bool = True

    @classmethod
    def on(cls) -> HarnessFlags:
        """Return flags with all code-level guards enabled."""
        return cls(True, True, True, True, True)

    @classmethod
    def off(cls) -> HarnessFlags:
        """Return flags with all code-level guards disabled (prompt-only baseline)."""
        return cls(False, False, False, False, False)

    def mode_label(self) -> str:
        """Return 'on', 'off', or 'loo_<flag>' for logging."""
        if all(asdict(self).values()):
            return "on"
        if not any(asdict(self).values()):
            return "off"
        off_flags = [k for k, v in asdict(self).items() if not v]
        if len(off_flags) == 1:
            return f"loo_{off_flags[0]}"
        return "custom"

    def to_dict(self) -> dict[str, bool]:
        """Serialize flags as a plain dictionary."""
        return asdict(self)
