"""Threaded OpenCV camera capture and MJPEG frame provider for dual views."""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass

import cv2
import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class CameraSpec:
    name: str
    index_or_path: int | str
    width: int = 640
    height: int = 480
    fps: int = 30
    rotation_deg: int = 0


class _CameraWorker:
    def __init__(self, spec: CameraSpec, mock: bool = False) -> None:
        self.spec = spec
        self.mock = mock
        self.rotation_deg = spec.rotation_deg % 360
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._jpeg: bytes = self._make_placeholder("CONNECTING")
        self._ok = False
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._run, name=f"skydrive-cam-{self.spec.name}", daemon=True
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

    def rotate_90(self) -> int:
        with self._lock:
            self.rotation_deg = (self.rotation_deg + 90) % 360
            return self.rotation_deg

    def get_jpeg(self) -> bytes:
        with self._lock:
            return self._jpeg

    @property
    def ok(self) -> bool:
        return self._ok

    def _apply_rotation(self, frame: np.ndarray, deg: int) -> np.ndarray:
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
        # Subtle grid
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
                jpg = self._make_placeholder("SIM MODE (NO CAMERA)")
                with self._lock:
                    self._jpeg = jpg
                time.sleep(0.5)
            return

        cap = cv2.VideoCapture(self.spec.index_or_path)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.spec.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.spec.height)
        cap.set(cv2.CAP_PROP_FPS, self.spec.fps)

        if not cap.isOpened():
            logger.warning("Failed to open camera %s (%s)", self.spec.name, self.spec.index_or_path)
            self._ok = False
            while not self._stop.is_set():
                jpg = self._make_placeholder("NO SIGNAL / CHECK PERMISSIONS")
                with self._lock:
                    self._jpeg = jpg
                time.sleep(1.0)
            return

        self._ok = True
        interval = 1.0 / max(self.spec.fps, 10)
        try:
            while not self._stop.is_set():
                t0 = time.perf_counter()
                ret, frame = cap.read()
                if ret and frame is not None:
                    with self._lock:
                        deg = self.rotation_deg
                    if deg:
                        frame = self._apply_rotation(frame, deg)
                    ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
                    if ok:
                        with self._lock:
                            self._jpeg = buf.tobytes()
                else:
                    self._ok = False
                    jpg = self._make_placeholder("FRAME READ FAILED")
                    with self._lock:
                        self._jpeg = jpg
                    time.sleep(0.25)
                dt = time.perf_counter() - t0
                if dt < interval:
                    time.sleep(interval - dt)
        finally:
            cap.release()


class CameraManager:
    def __init__(self, specs: list[CameraSpec], mock: bool = False) -> None:
        self.workers: dict[str, _CameraWorker] = {s.name: _CameraWorker(s, mock=mock) for s in specs}

    def start(self) -> None:
        for w in self.workers.values():
            w.start()

    def stop(self) -> None:
        for w in self.workers.values():
            w.stop()

    def get_jpeg(self, name: str) -> bytes | None:
        w = self.workers.get(name)
        return w.get_jpeg() if w else None

    def rotate(self, name: str) -> int:
        w = self.workers.get(name)
        return w.rotate_90() if w else 0

    def status(self) -> dict[str, dict[str, object]]:
        return {
            name: {"ok": w.ok, "rotation_deg": w.rotation_deg, "index": w.spec.index_or_path}
            for name, w in self.workers.items()
        }
