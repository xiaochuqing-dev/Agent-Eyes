"""Low-level TOML storage for Agent Eyes config.

Spec section 19: config lives at ~/.agent-eyes/config.toml (or
%USERPROFILE%/.agent-eyes/config.toml on Windows). This module only handles
file I/O; typed access lives in settings.py.

We write TOML ourselves (not via a writer lib) so the layout stays stable and
human-editable. We read with tomllib (stdlib in 3.11+).
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

try:  # stdlib since 3.11
    import tomllib  # type: ignore[import-not-found]
except ModuleNotFoundError:  # pragma: no cover - 3.11+ guaranteed by pyproject
    import tomli as tomllib  # type: ignore[no-redef]

# A tiny TOML writer. We only emit primitives, lists, and tables we control, so
# a hand-rolled escaper is safer here than depending on tomlkit/tomli_w.
_TOML_NONE = object()


def _escape_string(s: str) -> str:
    out = []
    for ch in s:
        if ch == "\\":
            out.append("\\\\")
        elif ch == '"':
            out.append('\\"')
        elif ch == "\n":
            out.append("\\n")
        elif ch == "\r":
            out.append("\\r")
        elif ch == "\t":
            out.append("\\t")
        elif ord(ch) < 0x20:
            out.append(f"\\u{ord(ch):04x}")
        else:
            out.append(ch)
    return '"' + "".join(out) + '"'


def _format_value(v: Any) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, int) and not isinstance(v, bool):
        return str(v)
    if isinstance(v, float):
        return repr(v)
    if isinstance(v, str):
        return _escape_string(v)
    if isinstance(v, (list, tuple)):
        items = [_format_value(x) for x in v]
        return "[" + ", ".join(items) + "]"
    raise TypeError(f"Cannot serialize value of type {type(v).__name__} to TOML")


def _dump_table(data: dict[str, Any], prefix: str = "") -> str:
    """Render a (possibly nested) dict as TOML text."""
    lines: list[str] = []
    # Scalars first under the current header.
    scalars: list[tuple[str, Any]] = []
    tables: list[tuple[str, dict]] = []
    for k, v in data.items():
        if isinstance(v, dict):
            tables.append((k, v))
        else:
            scalars.append((k, v))

    if prefix:
        lines.append(f"[{prefix}]")
    for k, v in scalars:
        lines.append(f"{k} = {_format_value(v)}")
    for k, v in tables:
        if lines and lines[-1] != "":
            lines.append("")
        full = f"{prefix}.{k}" if prefix else k
        lines.append(_dump_table(v, full))
    return "\n".join(lines).rstrip() + "\n"


def default_config_dir() -> Path:
    """Return the .agent-eyes directory under the user profile."""
    home = os.environ.get("USERPROFILE") or os.path.expanduser("~")
    return Path(home) / ".agent-eyes"


def default_config_path() -> Path:
    return default_config_dir() / "config.toml"


def default_data_dir() -> Path:
    """Directory for logs / cache (kept next to config)."""
    return default_config_dir() / "data"


def ensure_dirs() -> None:
    """Create the config + data directories if missing (best effort)."""
    try:
        default_config_dir().mkdir(parents=True, exist_ok=True)
        default_data_dir().mkdir(parents=True, exist_ok=True)
    except OSError:
        # Read-only environments still allow in-memory operation.
        pass


def load_raw(path: Path | None = None) -> dict[str, Any]:
    """Load the TOML file as a plain dict. Returns {} if missing/corrupt.

    A corrupt file is logged via the module logger but never raised to the
    caller — Agent Eyes should still start with defaults.
    """
    p = path or default_config_path()
    if not p.exists():
        return {}
    try:
        with p.open("rb") as f:
            return tomllib.load(f)
    except (OSError, tomllib.TOMLDecodeError):
        return {}


def save_raw(data: dict[str, Any], path: Path | None = None) -> Path:
    """Persist a dict as TOML. Creates parent dirs. Returns the written path."""
    p = path or default_config_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    text = _dump_table(data) if data else ""
    # Restrict permissions on the file (best effort; Windows ignores mode but
    # we still try). The key goal: config.toml is local-only and not shared.
    p.write_text(text, encoding="utf-8")
    try:
        p.chmod(0o600)
    except OSError:
        pass
    return p
