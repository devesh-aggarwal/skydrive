"""Structured JSONL session logger for Skydrive teleop commands and robot telemetry.

Writes to ~/.config/skydrive/logs/session-YYYYMMDD-HHMMSS.jsonl and updates a
`latest.jsonl` symlink so failures can be inspected directly after a session.
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

DEFAULT_LOG_DIR = Path.home() / ".config" / "skydrive" / "logs"


class SessionLogger:
    def __init__(self, log_dir: Path = DEFAULT_LOG_DIR, enabled: bool = True) -> None:
        self.enabled = enabled
        self.log_dir = log_dir
        self._lock = threading.Lock()
        self._fp: Any = None
        self.path: Path | None = None

        if self.enabled:
            try:
                self.log_dir.mkdir(parents=True, exist_ok=True)
                stamp = time.strftime("%Y%m%d-%H%M%S")
                self.path = self.log_dir / f"session-{stamp}.jsonl"
                self._fp = self.path.open("a", encoding="utf-8", buffering=1)
                latest = self.log_dir / "latest.jsonl"
                try:
                    if latest.is_symlink() or latest.exists():
                        latest.unlink()
                    os.symlink(self.path.name, latest)
                except OSError:
                    pass
                self.log_event("session_start", {"path": str(self.path)})
            except Exception as exc:
                logger.warning("Could not open session log: %s", exc)
                self.enabled = False

    def log_event(self, event: str, payload: dict[str, Any]) -> None:
        if not self.enabled or self._fp is None:
            return
        record = {"ts": round(time.time(), 3), "event": event, **payload}
        line = json.dumps(record, separators=(",", ":")) + "\n"
        with self._lock:
            if self._fp is not None:
                try:
                    self._fp.write(line)
                except Exception:
                    pass

    def close(self) -> None:
        if not self.enabled:
            return
        self.log_event("session_end", {})
        with self._lock:
            if self._fp is not None:
                try:
                    self._fp.flush()
                    self._fp.close()
                except Exception:
                    pass
                self._fp = None
