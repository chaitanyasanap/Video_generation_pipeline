"""Helpers for parsing JSON returned by language models."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

_FENCE_PATTERN = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)


def parse_model_json(text: str) -> Any:
    """Parse JSON from a model response.

    Handles Markdown code fences and leading/trailing prose.
    Raises ValueError if no complete JSON value can be parsed.
    """

    if not text or not text.strip():
        raise ValueError("Model returned an empty response.")

    cleaned = _FENCE_PATTERN.sub("", text.strip())

    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass

    # Fall back to the outermost JSON object or array.
    for opener, closer in (("{", "}"), ("[", "]")):
        start = cleaned.find(opener)
        end = cleaned.rfind(closer)
        if start != -1 and end > start:
            try:
                return json.loads(cleaned[start:end + 1])
            except json.JSONDecodeError:
                continue

    raise ValueError(
        "Model response is not valid JSON (it may be truncated)."
    )


def write_json(path: str | Path, data: Any) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(data, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return path


def read_json(path: str | Path) -> Any:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"JSON file not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))
