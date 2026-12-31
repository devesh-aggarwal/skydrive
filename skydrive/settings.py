"""Persistent user preferences (camera rotations, XY yaw alignment) stored in ~/.config/skydrive/settings.json."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

DEFAULT_SETTINGS_PATH = Path.home() / ".config" / "skydrive" / "settings.json"


def load_settings(path: Path = DEFAULT_SETTINGS_PATH) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception as exc:
        logger.warning("Failed to load settings from %s: %s", path, exc)
        return {}


def save_settings(updates: dict[str, Any], path: Path = DEFAULT_SETTINGS_PATH) -> None:
    try:
        data = load_settings(path)
        data.update(updates)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        tmp.replace(path)
    except Exception as exc:
        logger.warning("Failed to save settings to %s: %s", path, exc)
