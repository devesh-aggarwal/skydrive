"""Threaded OpenCV camera capture and event-driven MJPEG frame provider for multi-camera views."""

from __future__ import annotations

import logging
import re
import subprocess
import sys
import threading
import time
from dataclasses import dataclass

import cv2
import numpy as np

logger = logging.getLogger(__name__)

_MACBOOK_INCLUDE = ("macbook", "facetime")
_MACBOOK_EXCLUDE = (
    "display",
    "monitor",
    "studio",
    "desk view",
    "iphone",
    "ipad",
    "continuity",
    "capture screen",
    "virtual",
    "obs",
)


def is_macbook_camera_name(name: str) -> bool:
    """Return True only for built-in MacBook / FaceTime cameras (never external monitors or Desk View)."""
    low = name.strip().lower()
    if not low:
        return False
    if any(bad in low for bad in _MACBOOK_EXCLUDE):
        return False
    return any(good in low for good in _MACBOOK_INCLUDE)


def detect_macbook_camera() -> tuple[int, str] | None:
    """Detect the OpenCV AVFoundation index of the built-in MacBook camera (never a monitor camera)."""
    if sys.platform != "darwin":
        return None
    try:
        proc = subprocess.run(
            ["ffmpeg", "-f", "avfoundation", "-list_devices", "true", "-i", ""],
            capture_output=True,
            text=True,
            timeout=5,
        )
        out = (proc.stderr or "") + "\n" + (proc.stdout or "")
        in_video = False
        for line in out.splitlines():
            if "AVFoundation video devices:" in line:
                in_video = True
                continue
            if "AVFoundation audio devices:" in line:
                break
            if in_video:
                m = re.search(r"\[(\d+)\]\s+(.+)$", line)
                if m:
                    idx = int(m.group(1))
                    dev_name = m.group(2).strip()
                    if is_macbook_camera_name(dev_name):
                        return idx, dev_name
    except Exception as exc:
        logger.debug("ffmpeg AVFoundation camera probe failed: %s", exc)
    return None


@dataclass
class CameraSpec:
    name: str
    index_or_path: int | str
    width: int = 640
    height: int = 480
    fps: int = 30
    rotation_deg: int = 0
    enabled: bool = True
    device_label: str = ""


def _open_capture(spec: CameraSpec) -> cv2.VideoCapture:
    if sys.platform == "darwin" and isinstance(spec.index_or_path, int):
        cap = cv2.VideoCapture(spec.index_or_path, cv2.CAP_AVFOUNDATION)
    else:
        cap = cv2.VideoCapture(spec.index_or_path)
    if cap.isOpened():
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, spec.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, spec.height)
        cap.set(cv2.CAP_PROP_FPS, spec.fps)
    return cap


class _CameraWorker:
    def __init__(self, spec: CameraSpec, mock: bool = False) -> None:
        self.spec = spec
        self.mock = mock
        self.enabled = bool(spec.enabled)
        self.rotation_deg = spec.rotation_deg % 360
        self._cond = threading.Condition()
        self._stop = threading.Event()
        self._jpeg: bytes = self._make_placeholder("OFF" if not self.enabled else "CONNECTING")
        self._seq: int = 1
        self._ok = False
        self._thread: threading.Thread | None = None
        self._preopened_cap: cv2.VideoCapture | None = None

    def preopen(self) -> None:
        """Open VideoCapture on the main thread (required for macOS AVFoundation auth)."""
        if self.mock or not self.enabled:
            return
        try:
            cap = _open_capture(self.spec)
            if cap.isOpened():
                self._preopened_cap = cap
                self._ok = True
            else:
                cap.release()
                logger.warning("Failed to open camera %s (%s)", self.spec.name, self.spec.index_or_path)
        except Exception as exc:
            logger.warning("Camera preopen error for %s: %s", self.spec.name, exc)

    def start(self) -> None:
        if not self.enabled:
            return
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._run, name=f"skydrive-cam-{self.spec.name}", daemon=True
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        with self._cond:
            self._cond.notify_all()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        if self._preopened_cap is not None:
            try:
                self._preopened_cap.release()
            except Exception:
                pass
            self._preopened_cap = None
        self._ok = False

    def set_enabled(self, enabled: bool) -> bool:
        want = bool(enabled)
        if want == self.enabled:
            if want and (self._thread is None or not self._thread.is_alive()):
                self.start()
            return self.enabled
        self.enabled = want
        if want:
            self._publish(self._make_placeholder("CONNECTING"))
            self.start()
        else:
            self.stop()
            self._publish(self._make_placeholder("OFF"))
        return self.enabled

    def rotate_90(self) -> int:
        with self._cond:
            self.rotation_deg = (self.rotation_deg + 90) % 360
            return self.rotation_deg

    def _publish(self, jpg: bytes) -> None:
        with self._cond:
            self._jpeg = jpg
            self._seq += 1
            self._cond.notify_all()

    def get_jpeg(self) -> bytes:
        with self._cond:
            return self._jpeg

    def wait_next_frame(self, last_seq: int, timeout: float = 0.5) -> tuple[bytes, int]:
        """Block until a newer frame than last_seq arrives or timeout/stop."""
        with self._cond:
            if self._seq == last_seq and not self._stop.is_set():
                self._cond.wait(timeout=timeout)
            return self._jpeg, self._seq

    @property
    def ok(self) -> bool:
        return self._ok

    @staticmethod
    def _apply_rotation(frame: np.ndarray, deg: int) -> np.ndarray:
        if deg == 90:
            return cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
        if deg == 180:
            return cv2.rotate(frame, cv2.ROTATE_180)
        if deg == 270:
            return cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
        return frame

    def _make_placeholder(self, msg: str) -> bytes:
        h, w = self.spec.height, self.spec.width
        img = np.full((h, w, 3), 16, dtype=np.uint8)
        for x in range(0, w, 40):
            cv2.line(img, (x, 0), (x, h), (28, 32, 38), 1)
        for y in range(0, h, 40):
            cv2.line(img, (0, y), (w, y), (28, 32, 38), 1)
        cv2.line(img, (w // 2 - 16, h // 2), (w // 2 + 16, h // 2), (70, 80, 95), 1)
        cv2.line(img, (w // 2, h // 2 - 16), (w // 2, h // 2 + 16), (70, 80, 95), 1)
        label = f"{self.spec.name.upper()} [CAM {self.spec.index_or_path}]"
        cv2.putText(img, label, (18, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (180, 190, 205), 1, cv2.LINE_AA)
        cv2.putText(img, msg, (18, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (120, 130, 145), 1, cv2.LINE_AA)
        ts = time.strftime("%H:%M:%S")
        cv2.putText(img, ts, (w - 92, h - 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (90, 100, 115), 1, cv2.LINE_AA)
        ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        return buf.tobytes() if ok else b""

    def _run(self) -> None:
        if self.mock:
            self._ok = False
            while not self._stop.is_set():
                self._publish(self._make_placeholder("SIM MODE (NO CAMERA)"))
                self._stop.wait(0.5)
            return

        cap = self._preopened_cap
        self._preopened_cap = None
        if cap is None:
            cap = _open_capture(self.spec)

        if not cap.isOpened():
            self._ok = False
            self._publish(self._make_placeholder("NO SIGNAL / CHECK PERMISSIONS"))
            # Retry opening periodically with backoff
            while not self._stop.is_set():
                if self._stop.wait(3.0):
                    return
                cap.release()
                cap = _open_capture(self.spec)
                if cap.isOpened():
                    logger.info("Camera %s (%s) recovered", self.spec.name, self.spec.index_or_path)
                    break
                self._publish(self._make_placeholder("NO SIGNAL / CHECK PERMISSIONS"))

        self._ok = True
        max_w = max(self.spec.width, 640)
        try:
            while not self._stop.is_set():
                ret, frame = cap.read()
                if ret and frame is not None:
                    self._ok = True
                    fh, fw = frame.shape[:2]
                    if fw > max_w + 160:
                        scale = max_w / float(fw)
                        frame = cv2.resize(
                            frame,
                            (int(round(fw * scale)), int(round(fh * scale))),
                            interpolation=cv2.INTER_AREA,
                        )
                    with self._cond:
                        deg = self.rotation_deg
                    if deg:
                        frame = self._apply_rotation(frame, deg)
                    ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
                    if ok:
                        self._publish(buf.tobytes())
                else:
                    self._ok = False
                    self._publish(self._make_placeholder("FRAME READ FAILED"))
                    self._stop.wait(0.25)
        finally:
            cap.release()


class CameraManager:
    def __init__(self, specs: list[CameraSpec], mock: bool = False) -> None:
        self.workers: dict[str, _CameraWorker] = {s.name: _CameraWorker(s, mock=mock) for s in specs}

    def preopen(self) -> None:
        """Sequentially pre-open cameras on the main thread (macOS AVFoundation safe)."""
        for w in self.workers.values():
            w.preopen()

    def start(self) -> None:
        for w in self.workers.values():
            w.start()

    def stop(self) -> None:
        for w in self.workers.values():
            w.stop()

    def get_jpeg(self, name: str) -> bytes | None:
        w = self.workers.get(name)
        return w.get_jpeg() if w else None

    def wait_next_frame(self, name: str, last_seq: int, timeout: float = 0.5) -> tuple[bytes | None, int]:
        w = self.workers.get(name)
        if not w:
            return None, last_seq
        return w.wait_next_frame(last_seq, timeout=timeout)

    def rotate(self, name: str) -> int:
        w = self.workers.get(name)
        return w.rotate_90() if w else 0

    def set_enabled(self, name: str, enabled: bool) -> bool:
        w = self.workers.get(name)
        if not w:
            return False
        return w.set_enabled(enabled)

    def status(self) -> dict[str, dict[str, object]]:
        return {
            name: {
                "ok": w.ok,
                "enabled": w.enabled,
                "rotation_deg": w.rotation_deg,
                "index": w.spec.index_or_path,
                "label": w.spec.device_label or name,
            }
            for name, w in self.workers.items()
        }
