"""Automatic multi-camera + telemetry session recorder for Skydrive.

Records every active camera feed (H.264 MP4) alongside synchronized robot
telemetry and user commands into `<repo>/recordings/session-YYYYMMDD-HHMMSS/`.
"""

from __future__ import annotations

import json
import logging
import queue
import shutil
import threading
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .cameras import CameraManager
from .robot import RobotController

logger = logging.getLogger(__name__)

DEFAULT_RECORDINGS_DIR = Path(__file__).resolve().parent.parent / "recordings"


def _open_video_writer(path: Path, fps: float, size: tuple[int, int]) -> cv2.VideoWriter | None:
    """Open an MP4 VideoWriter preferring H.264 (avc1) with mp4v fallback."""
    for fourcc_str in ("avc1", "mp4v"):
        fourcc = cv2.VideoWriter_fourcc(*fourcc_str)
        writer = cv2.VideoWriter(str(path), fourcc, fps, size)
        if writer.isOpened():
            return writer
        writer.release()
    return None


class SessionRecorder:
    def __init__(
        self,
        robot: RobotController,
        cameras: CameraManager,
        *,
        recordings_dir: Path = DEFAULT_RECORDINGS_DIR,
        fps: float = 20.0,
        enabled: bool = True,
    ) -> None:
        self.robot = robot
        self.cameras = cameras
        self.recordings_dir = Path(recordings_dir)
        self.fps = float(max(5.0, min(fps, 30.0)))
        self.enabled = bool(enabled)

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._cmd_queue: queue.SimpleQueue[dict[str, Any]] = queue.SimpleQueue()
        self._thread: threading.Thread | None = None

        self.active: bool = False
        self.session_dir: Path | None = None
        self.started_ts: float = 0.0
        self.stopped_ts: float = 0.0
        self.decision: str | None = None  # "keep" | "discard" | None (not yet decided)
        self.discarded: bool = False

        self._writers: dict[str, cv2.VideoWriter] = {}
        self._writer_sizes: dict[str, tuple[int, int]] = {}
        self._frame_counts: dict[str, int] = {}
        self._cmd_count: int = 0
        self._telemetry_fp: Any = None

    def start(self) -> None:
        if not self.enabled or self.active:
            return
        try:
            self.recordings_dir.mkdir(parents=True, exist_ok=True)
            stamp = time.strftime("%Y%m%d-%H%M%S")
            session_dir = self.recordings_dir / f"session-{stamp}"
            suffix = 1
            while session_dir.exists():
                session_dir = self.recordings_dir / f"session-{stamp}-{suffix}"
                suffix += 1
            session_dir.mkdir(parents=True, exist_ok=True)

            tele_path = session_dir / "telemetry.jsonl"
            fp = tele_path.open("a", encoding="utf-8", buffering=65536)
        except Exception as exc:
            logger.warning("Failed to start session recording: %s", exc)
            self.enabled = False
            return

        with self._lock:
            self.session_dir = session_dir
            self._telemetry_fp = fp
            self.started_ts = time.time()
            self.stopped_ts = 0.0
            self.active = True
            self.decision = None
            self.discarded = False
            self._frame_counts = {}
            self._cmd_count = 0

        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run, name="skydrive-recorder", daemon=True)
        self._thread.start()
        logger.info("Recording started: %s", session_dir)

    def _write_telemetry_line(self, record: dict[str, Any]) -> None:
        line = json.dumps(record, separators=(",", ":")) + "\n"
        with self._lock:
            if self._telemetry_fp is not None:
                try:
                    self._telemetry_fp.write(line)
                except Exception:
                    pass

    def _drain_cmd_queue(self) -> None:
        while True:
            try:
                rec = self._cmd_queue.get_nowait()
            except queue.Empty:
                break
            self._write_telemetry_line(rec)

    def record_command(self, msg: dict[str, Any], state: dict[str, Any] | None = None) -> None:
        """Enqueue a command event lock-free (zero disk I/O on the WebSocket command hot-path)."""
        if not self.active:
            return
        now = time.time()
        rec: dict[str, Any] = {
            "t": round(now - self.started_ts, 4),
            "ts": round(now, 4),
            "event": "cmd",
            "msg": msg,
        }
        if state is not None:
            rec["status"] = state.get("status")
            rec["ee"] = state.get("ee")
            rec["target_ee"] = state.get("target_ee")
            rec["joints"] = state.get("joints")
        self._cmd_queue.put_nowait(rec)
        with self._lock:
            self._cmd_count += 1

    def _run(self) -> None:
        dt = 1.0 / self.fps
        next_t = time.perf_counter()
        while not self._stop_event.is_set():
            now = time.perf_counter()
            self._capture_tick()
            next_t += dt
            if next_t < now - dt:
                next_t = now
            wait_s = next_t - time.perf_counter()
            if wait_s > 0:
                self._stop_event.wait(timeout=wait_s)

    def _capture_tick(self) -> None:
        session_dir = self.session_dir
        if session_dir is None:
            return

        # 1) Write frames for all enabled cameras that have a live frame
        for name, worker in list(self.cameras.workers.items()):
            if not worker.enabled:
                continue
            frame = worker.get_frame()
            if frame is None:
                continue
            fh, fw = frame.shape[:2]
            if fw <= 0 or fh <= 0:
                continue
            writer = self._writers.get(name)
            if writer is None:
                size = (fw, fh)
                writer = _open_video_writer(session_dir / f"{name}.mp4", self.fps, size)
                if writer is None:
                    logger.warning("Could not open VideoWriter for camera %s", name)
                    continue
                self._writers[name] = writer
                self._writer_sizes[name] = size
                self._frame_counts[name] = 0
            else:
                target_w, target_h = self._writer_sizes[name]
                if (fw, fh) != (target_w, target_h):
                    frame = cv2.resize(frame, (target_w, target_h), interpolation=cv2.INTER_AREA)
            try:
                writer.write(frame)
                self._frame_counts[name] = self._frame_counts.get(name, 0) + 1
            except Exception as exc:
                logger.debug("Frame write failed for %s: %s", name, exc)

        # 2) Drain any queued command events and write synchronized telemetry snapshot
        self._drain_cmd_queue()
        try:
            st = self.robot.get_state()
            self._write_telemetry_line(
                {
                    "t": round(time.time() - self.started_ts, 4),
                    "ts": round(time.time(), 4),
                    "event": "state",
                    "step_level": st.get("step_level"),
                    "status": st.get("status"),
                    "moving": st.get("moving"),
                    "ee": st.get("ee"),
                    "target_ee": st.get("target_ee"),
                    "joints": st.get("joints"),
                    "trim_joints": st.get("trim_joints"),
                    "strike_timeouts": st.get("strike_timeouts"),
                }
            )
        except Exception:
            pass

    def stop(self) -> None:
        if not self.active and self._thread is None:
            return
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=3.0)
            self._thread = None
        self._drain_cmd_queue()

        with self._lock:
            self.active = False
            if self.stopped_ts == 0.0:
                self.stopped_ts = time.time()
            writers = list(self._writers.values())
            self._writers.clear()
            self._writer_sizes.clear()
            fp = self._telemetry_fp
            self._telemetry_fp = None
            session_dir = self.session_dir
            meta = {
                "started_ts": self.started_ts,
                "stopped_ts": self.stopped_ts,
                "duration_s": round(max(0.0, self.stopped_ts - self.started_ts), 2),
                "fps": self.fps,
                "cameras": dict(self._frame_counts),
                "commands": self._cmd_count,
            }

        for w in writers:
            try:
                w.release()
            except Exception:
                pass
        if fp is not None:
            try:
                fp.flush()
                fp.close()
            except Exception:
                pass

        if session_dir is not None and session_dir.exists() and not self.discarded:
            try:
                (session_dir / "metadata.json").write_text(
                    json.dumps(meta, indent=2) + "\n", encoding="utf-8"
                )
            except Exception as exc:
                logger.warning("Failed to write recording metadata: %s", exc)

    def finalize(self, keep: bool) -> None:
        """Idempotently stop recording and either keep the session folder or move it to recordings/_trash/."""
        with self._lock:
            if self.decision is not None and not self.active:
                return
            self.decision = "keep" if keep else "discard"
        self.stop()
        if not keep and not self.discarded and self.session_dir is not None and self.session_dir.exists():
            try:
                trash_dir = self.recordings_dir / "_trash"
                trash_dir.mkdir(parents=True, exist_ok=True)
                dest = trash_dir / self.session_dir.name
                suffix = 1
                while dest.exists():
                    dest = trash_dir / f"{self.session_dir.name}-{suffix}"
                    suffix += 1
                shutil.move(str(self.session_dir), str(dest))
                with self._lock:
                    self.session_dir = dest
                    self.discarded = True
                logger.info("Recording moved to trash: %s", dest)
            except Exception as exc:
                logger.warning("Failed to move discarded recording %s to trash: %s", self.session_dir, exc)

    def status(self) -> dict[str, Any]:
        with self._lock:
            if not self.enabled or self.session_dir is None:
                return {"enabled": False, "active": False}
            end_t = time.time() if self.active else (self.stopped_ts or time.time())
            dur = max(0.0, end_t - self.started_ts) if self.started_ts else 0.0
            return {
                "enabled": True,
                "active": self.active,
                "session_name": self.session_dir.name,
                "path": str(self.session_dir),
                "duration_s": round(dur, 1),
                "cameras": dict(self._frame_counts),
                "commands": self._cmd_count,
                "decision": self.decision,
            }
