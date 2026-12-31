"""Path helpers so pipeline outputs stay portable."""

from __future__ import annotations

from pathlib import Path


def to_relative(path: str | Path, base_dir: str | Path) -> str:
    """Return path relative to base_dir (POSIX style) when possible."""

    path = Path(path).resolve()
    base_dir = Path(base_dir).resolve()

    try:
        return path.relative_to(base_dir).as_posix()
    except ValueError:
        return str(path)


def resolve_path(path: str | Path, base_dir: str | Path) -> Path:
    """Resolve a stored path against base_dir, falling back to CWD."""

    candidate = Path(path)

    if candidate.is_absolute():
        return candidate

    in_base = Path(base_dir) / candidate
    if in_base.exists():
        return in_base

    return candidate
