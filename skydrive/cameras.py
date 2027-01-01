"""Threaded OpenCV camera capture and event-driven MJPEG frame provider for multi-camera views."""

from __future__ import annotations

import ctypes
import ctypes.util
import logging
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


def is_iphone_camera_name(name: str) -> bool:
    """Return True only for iPhone / iPad Continuity Camera (excluding Desk View and screen captures)."""
    low = name.strip().lower()
    if not low:
        return False
    if any(bad in low for bad in ("desk view", "capture screen", "virtual", "obs")):
        return False
    return "iphone" in low or "ipad" in low or "continuity" in low


def _sort_avf_devices_for_opencv(devices: list[tuple[str, str, str]]) -> list[tuple[int, str, str, str]]:
    """Sort (unique_id, localized_name, model_id) by uniqueID ascending to match OpenCV CAP_AVFOUNDATION."""
    ordered = sorted(devices, key=lambda d: d[0])
    return [(idx, uid, name, model) for idx, (uid, name, model) in enumerate(ordered)]


def _list_avfoundation_cameras_objc() -> list[tuple[int, str]]:
    """Query macOS AVFoundation video devices in OpenCV's exact CAP_AVFOUNDATION index order (sorted by uniqueID)."""
    objc_path = ctypes.util.find_library("objc")
    if not objc_path:
        return []
    objc = ctypes.cdll.LoadLibrary(objc_path)
    ctypes.cdll.LoadLibrary("/System/Library/Frameworks/AVFoundation.framework/AVFoundation")
    ctypes.cdll.LoadLibrary("/System/Library/Frameworks/Foundation.framework/Foundation")

    objc.objc_getClass.restype = ctypes.c_void_p
    objc.objc_getClass.argtypes = [ctypes.c_char_p]
    objc.sel_registerName.restype = ctypes.c_void_p
    objc.sel_registerName.argtypes = [ctypes.c_char_p]

    msg_0 = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p)(("objc_msgSend", objc))
    msg_1 = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p)(("objc_msgSend", objc))
    msg_i = ctypes.CFUNCTYPE(ctypes.c_long, ctypes.c_void_p, ctypes.c_void_p)(("objc_msgSend", objc))
    msg_1i = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_long)(("objc_msgSend", objc))
    msg_s = ctypes.CFUNCTYPE(ctypes.c_char_p, ctypes.c_void_p, ctypes.c_void_p)(("objc_msgSend", objc))
    msg_str = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_char_p)(("objc_msgSend", objc))

    ns_string = objc.objc_getClass(b"NSString")
    media_video = msg_str(ns_string, objc.sel_registerName(b"stringWithUTF8String:"), b"vide")
    av_device = objc.objc_getClass(b"AVCaptureDevice")
    arr = msg_1(av_device, objc.sel_registerName(b"devicesWithMediaType:"), media_video)
    if not arr:
        return []

    count = msg_i(arr, objc.sel_registerName(b"count"))
    sel_at = objc.sel_registerName(b"objectAtIndex:")
    sel_uid = objc.sel_registerName(b"uniqueID")
    sel_name = objc.sel_registerName(b"localizedName")
    sel_model = objc.sel_registerName(b"modelID")
    sel_utf8 = objc.sel_registerName(b"UTF8String")

    raw_devs: list[tuple[str, str, str]] = []
    for i in range(count):
        dev = msg_1i(arr, sel_at, i)
        uid_b = msg_s(msg_0(dev, sel_uid), sel_utf8)
        name_b = msg_s(msg_0(dev, sel_name), sel_utf8)
        model_b = msg_s(msg_0(dev, sel_model), sel_utf8)
        uid = uid_b.decode("utf-8", errors="replace").strip() if uid_b else ""
        name = name_b.decode("utf-8", errors="replace").strip() if name_b else ""
        model = model_b.decode("utf-8", errors="replace").strip() if model_b else ""
        raw_devs.append((uid, name, model))

    return [(idx, name) for idx, _uid, name, _model in _sort_avf_devices_for_opencv(raw_devs)]


def detect_macbook_camera() -> tuple[int, str] | None:
    """Detect the OpenCV CAP_AVFOUNDATION index of the built-in MacBook camera (never a monitor or iPhone camera)."""
    if sys.platform != "darwin":
        return None
    try:
        devices = _list_avfoundation_cameras_objc()
    except Exception as exc:
        logger.warning("AVFoundation camera probe failed: %s", exc)
        return None
    for idx, dev_name in devices:
        if is_macbook_camera_name(dev_name):
            return idx, dev_name
    return None


def detect_iphone_camera() -> tuple[int, str] | None:
    """Detect the OpenCV CAP_AVFOUNDATION index of an iPhone/iPad Continuity Camera (never Desk View)."""
    if sys.platform != "darwin":
        return None
    try:
        devices = _list_avfoundation_cameras_objc()
    except Exception as exc:
        logger.warning("AVFoundation camera probe failed: %s", exc)
        return None
    for idx, dev_name in devices:
        if is_iphone_camera_name(dev_name):
            return idx, dev_name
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
        self._frame: np.ndarray | None = None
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

    def _publish(self, jpg: bytes, frame: np.ndarray | None = None) -> None:
        with self._cond:
            self._jpeg = jpg
            self._frame = frame
            self._seq += 1
            self._cond.notify_all()

    def get_jpeg(self) -> bytes:
        with self._cond:
            return self._jpeg

    def get_frame(self) -> np.ndarray | None:
        """Return latest immutable frame by reference (zero-copy, avoids holding _cond during memcpy)."""
        with self._cond:
            return self._frame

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

    def _make_placeholder_img(self, msg: str) -> np.ndarray:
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
        return img

    def _make_placeholder(self, msg: str) -> bytes:
        img = self._make_placeholder_img(msg)
        ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        return buf.tobytes() if ok else b""

    def _run(self) -> None:
        if self.mock:
            self._ok = False
            while not self._stop.is_set():
                img = self._make_placeholder_img("SIM MODE (NO CAMERA)")
                ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
                if ok:
                    self._publish(buf.tobytes(), frame=img)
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
                        self._publish(buf.tobytes(), frame=frame)
                else:
                    self._ok = False
                    self._publish(self._make_placeholder("FRAME READ FAILED"))
                    self._stop.wait(0.25)
        finally:
            cap.release()


class CameraManager:
    def __init__(self, specs: list[CameraSpec], mock: bool = False) -> None:
        self.mock = mock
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

    def ensure_extra_camera(
        self,
        name: str,
        width: int = 640,
        height: int = 480,
        fps: int = 30,
        rotation_deg: int = 0,
    ) -> _CameraWorker | None:
        """Re-detect optional 'macbook' or 'iphone' Continuity camera on demand."""
        if name not in ("macbook", "iphone"):
            return self.workers.get(name)
        if self.mock:
            return self.workers.get(name)
        detected = detect_macbook_camera() if name == "macbook" else detect_iphone_camera()
        if detected is None:
            return None
        cam_idx, cam_label = detected
        existing = self.workers.get(name)
        if existing is not None:
            existing.spec.index_or_path = cam_idx
            existing.spec.device_label = cam_label
            return existing
        spec = CameraSpec(
            name,
            cam_idx,
            width=width,
            height=height,
            fps=fps,
            rotation_deg=rotation_deg,
            enabled=False,
            device_label=cam_label,
        )
        worker = _CameraWorker(spec, mock=False)
        self.workers[name] = worker
        return worker

    def set_enabled(self, name: str, enabled: bool) -> bool:
        if name in ("macbook", "iphone") and enabled and not self.mock:
            w = self.ensure_extra_camera(name)
            if w is None:
                return False
        else:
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
