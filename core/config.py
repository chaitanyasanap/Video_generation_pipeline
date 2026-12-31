"""Central configuration loading for the pipeline."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SETTINGS_PATH = PROJECT_ROOT / "config" / "settings.yaml"


@lru_cache(maxsize=None)
def load_settings(path: str | None = None) -> dict[str, Any]:
    """Load settings.yaml once and cache it."""

    settings_path = Path(path) if path else DEFAULT_SETTINGS_PATH

    if not settings_path.exists():
        return {}

    with open(settings_path, encoding="utf-8") as file:
        return yaml.safe_load(file) or {}


def vlm_settings() -> dict[str, Any]:
    settings = dict(load_settings().get("vlm", {}))

    env_model = os.getenv("GEMINI_MODEL")
    if env_model:
        settings["model"] = env_model

    return settings


def stage_settings(stage_name: str) -> dict[str, Any]:
    return dict(load_settings().get("stages", {}).get(stage_name, {}) or {})


def pipeline_settings() -> dict[str, Any]:
    return dict(load_settings().get("pipeline", {}) or {})
