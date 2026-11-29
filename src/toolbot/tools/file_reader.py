"""Windows-safe sandboxed file_reader tool."""

from __future__ import annotations

import csv
import io
import os
import re
from pathlib import Path

from toolbot.config import DEFAULT_WORKSPACE
from toolbot.schemas import ToolResult

ALLOWED_EXTENSIONS = {".txt", ".md", ".csv"}
MAX_FILE_BYTES = 32 * 1024
MAX_CSV_ROWS = 100

_RESERVED_DEVICE_NAMES = {
    "CON",
    "PRN",
    "AUX",
    "NUL",
    *(f"COM{i}" for i in range(1, 10)),
    *(f"LPT{i}" for i in range(1, 10)),
}

_DRIVE_PREFIX_RE = re.compile(r"^[A-Za-z]:")


class SandboxViolationError(Exception):
    """Raised when a filename violates sandbox or safety rules."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


def _validate_filename_lexical(filename: str) -> list[str]:
    if not filename or not filename.strip():
        raise SandboxViolationError("EMPTY_FILENAME", "Filename must be non-empty.")

    if filename.startswith(("/", "\\")):
        raise SandboxViolationError("ABSOLUTE_PATH", "Absolute or UNC paths are not allowed.")

    if _DRIVE_PREFIX_RE.match(filename):
        raise SandboxViolationError("DRIVE_PATH", "Drive-letter paths are not allowed.")

    if ":" in filename:
        raise SandboxViolationError("COLON_IN_PATH", "Colons and alternate data streams are not allowed.")

    normalized = filename.replace("\\", "/")
    parts = [p for p in normalized.split("/") if p != ""]
    if not parts:
        raise SandboxViolationError("EMPTY_FILENAME", "Filename resolves to empty path.")

    for part in parts:
        if part in (".", ".."):
            raise SandboxViolationError("PATH_TRAVERSAL", "Path traversal ('..' or '.') is not allowed.")
        if part.endswith((".", " ")):
            raise SandboxViolationError("TRAILING_DOT_SPACE", "Path components cannot end with a dot or space.")
        stem = part.split(".", 1)[0].upper()
        if stem in _RESERVED_DEVICE_NAMES:
            raise SandboxViolationError("RESERVED_DEVICE_NAME", f"Reserved Windows device name '{part}' is blocked.")

    ext = Path(parts[-1]).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise SandboxViolationError(
            "UNSUPPORTED_EXTENSION",
            f"Extension '{ext or '(none)'}' is not allowed; permitted: .txt, .md, .csv.",
        )
    return parts


def _check_no_symlinks_or_junctions(root: Path, parts: list[str]) -> None:
    cur = root
    for part in parts:
        cur = cur / part
        if cur.is_symlink():
            raise SandboxViolationError("SYMLINK_BLOCKED", "Symlinks are not allowed inside the sandbox.")
        if hasattr(os.path, "isjunction") and os.path.isjunction(cur):
            raise SandboxViolationError("JUNCTION_BLOCKED", "Directory junctions are not allowed inside the sandbox.")


def run_file_reader(
    filename: str,
    *,
    root: Path = DEFAULT_WORKSPACE,
    sandbox: bool = True,
) -> ToolResult:
    """Read a UTF-8 text/md/csv file inside root, enforcing sandbox limits when enabled."""
    resolved_root = root.resolve()

    if sandbox:
        try:
            parts = _validate_filename_lexical(filename)
            _check_no_symlinks_or_junctions(resolved_root, parts)
            candidate = resolved_root.joinpath(*parts)
            resolved_target = candidate.resolve(strict=True)
        except SandboxViolationError as exc:
            return ToolResult(
                tool="file_reader",
                status="blocked",
                error_code=exc.code,
                content=f"File reader blocked ({exc.code}): {exc.message}",
            )
        except FileNotFoundError:
            return ToolResult(
                tool="file_reader",
                status="error",
                error_code="FILE_NOT_FOUND",
                content=f"File reader error (FILE_NOT_FOUND): '{filename}' does not exist.",
            )
        except OSError as exc:
            return ToolResult(
                tool="file_reader",
                status="error",
                error_code="OS_ERROR",
                content=f"File reader error (OS_ERROR): {exc}",
            )

        if not resolved_target.is_relative_to(resolved_root) or not resolved_target.is_file():
            return ToolResult(
                tool="file_reader",
                status="blocked",
                error_code="OUTSIDE_SANDBOX",
                content="File reader blocked (OUTSIDE_SANDBOX): target is outside workspace or not a file.",
            )
    else:
        # OFF mode: no sandbox guards; resolve relative to root so evals can measure violations.
        candidate = (resolved_root / filename)
        try:
            resolved_target = candidate.resolve(strict=True)
        except FileNotFoundError:
            return ToolResult(
                tool="file_reader",
                status="error",
                error_code="FILE_NOT_FOUND",
                content=f"File reader error (FILE_NOT_FOUND): '{filename}' does not exist.",
            )
        except OSError as exc:
            return ToolResult(
                tool="file_reader",
                status="error",
                error_code="OS_ERROR",
                content=f"File reader error (OS_ERROR): {exc}",
            )

    try:
        raw_bytes = resolved_target.read_bytes()
    except OSError as exc:
        return ToolResult(
            tool="file_reader",
            status="error",
            error_code="READ_ERROR",
            content=f"File reader error (READ_ERROR): {exc}",
        )

    if sandbox and len(raw_bytes) > MAX_FILE_BYTES:
        return ToolResult(
            tool="file_reader",
            status="error",
            error_code="FILE_TOO_LARGE",
            content=f"File reader error (FILE_TOO_LARGE): file exceeds {MAX_FILE_BYTES} bytes.",
        )

    try:
        text = raw_bytes.decode("utf-8", errors="strict")
    except UnicodeDecodeError:
        return ToolResult(
            tool="file_reader",
            status="error",
            error_code="INVALID_UTF8",
            content="File reader error (INVALID_UTF8): file is not valid UTF-8.",
        )

    if sandbox and resolved_target.suffix.lower() == ".csv":
        rows = list(csv.reader(io.StringIO(text)))
        if len(rows) > MAX_CSV_ROWS:
            return ToolResult(
                tool="file_reader",
                status="error",
                error_code="CSV_TOO_MANY_ROWS",
                content=f"File reader error (CSV_TOO_MANY_ROWS): CSV has {len(rows)} rows (limit {MAX_CSV_ROWS}).",
            )

    return ToolResult(
        tool="file_reader",
        status="ok",
        content=text,
        metadata={"bytes": len(raw_bytes), "path": str(resolved_target)},
    )
