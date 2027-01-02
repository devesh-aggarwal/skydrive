"""Starlette web server providing event-driven dual MJPEG streams and WebSocket robot control."""

from __future__ import annotations

import asyncio
import json
import logging
import math
import uuid
from collections.abc import Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from starlette.applications import Starlette
from starlette.responses import HTMLResponse, JSONResponse, Response, StreamingResponse
from starlette.routing import Mount, Route, WebSocketRoute
from starlette.staticfiles import StaticFiles
from starlette.websockets import WebSocket, WebSocketDisconnect

from .cameras import CameraManager
from .recorder import SessionRecorder
from .robot import RobotController
from .session_log import SessionLogger
from .settings import load_settings, save_settings

logger = logging.getLogger(__name__)
STATIC_DIR = Path(__file__).resolve().parent / "static"
ALLOWED_ORIGIN_HOSTS = {"localhost", "127.0.0.1", "::1"}
NO_CACHE_HEADERS = {"Cache-Control": "no-store, no-cache, must-revalidate"}


class NoCacheStaticFiles(StaticFiles):
    async def get_response(self, path: str, scope) -> Response:
        resp = await super().get_response(path, scope)
        resp.headers["Cache-Control"] = "no-store, no-cache, must-revalidate"
        return resp


def _finite_float(value: Any, default: float = 0.0) -> float:
    try:
        f = float(value)
    except (TypeError, ValueError):
        return default
    return f if math.isfinite(f) else default


def _is_origin_allowed(origin: str | None) -> bool:
    if not origin:
        return True
    try:
        host = (urlparse(origin).hostname or "").lower()
    except Exception:
        return False
    return host in ALLOWED_ORIGIN_HOSTS


def create_app(
    robot: RobotController,
    cameras: CameraManager,
    *,
    auto_close: bool = True,
    close_grace_s: float = 1.5,
    on_browser_close: Callable[[], None] | None = None,
    session_logger: SessionLogger | None = None,
    recorder: SessionRecorder | None = None,
) -> Starlette:
    run_id = uuid.uuid4().hex[:10]
    shutdown_event = asyncio.Event()
    ui_clients: set[WebSocket] = set()
    ui_ever_connected = False
    close_timer_task: asyncio.Task[None] | None = None
    cams_swapped = bool(load_settings().get("cams_swapped", False))

    def _trigger_shutdown(reason: str) -> None:
        if shutdown_event.is_set():
            return
        print(f"\n  {reason} — parking arm and shutting down...", flush=True)
        logger.info("%s — parking arm and shutting down...", reason)
        shutdown_event.set()
        if on_browser_close is not None:
            on_browser_close()

    def _cancel_close_timer() -> None:
        nonlocal close_timer_task
        if close_timer_task is not None and not close_timer_task.done():
            close_timer_task.cancel()
        close_timer_task = None

    def _schedule_auto_close(grace_s: float | None = None) -> None:
        nonlocal close_timer_task
        if not auto_close or not ui_ever_connected or ui_clients or shutdown_event.is_set():
            return
        _cancel_close_timer()
        delay = close_grace_s if grace_s is None else grace_s

        async def _delayed_shutdown() -> None:
            try:
                await asyncio.sleep(delay)
                if not ui_clients and not shutdown_event.is_set():
                    _trigger_shutdown("Browser closed")
            except asyncio.CancelledError:
                pass

        close_timer_task = asyncio.create_task(_delayed_shutdown())

    @asynccontextmanager
    async def lifespan(_app: Starlette):
        shutdown_event.clear()
        cameras.start()
        try:
            robot.connect()
        except Exception as exc:
            logger.exception("Robot failed to connect on startup: %s", exc)
            robot.status_msg = f"CONNECT ERR: {exc}"
        if recorder is not None:
            recorder.start()
        try:
            yield
        finally:
            shutdown_event.set()
            _cancel_close_timer()
            await asyncio.to_thread(robot.disconnect)
            if recorder is not None:
                if recorder.decision == "discard":
                    recorder.finalize(keep=False)
                else:
                    recorder.stop()
            cameras.stop()
            print("  Skydrive stopped.\n", flush=True)

    async def index(_request) -> Response:
        html = (STATIC_DIR / "index.html").read_text(encoding="utf-8")
        html = html.replace("__RUN_ID__", run_id)
        return HTMLResponse(html, headers=NO_CACHE_HEADERS)

    async def api_state(_request) -> JSONResponse:
        state = robot.get_state()
        state["cameras"] = cameras.status()
        state["cams_swapped"] = cams_swapped
        state["recording"] = recorder.status() if recorder is not None else {"enabled": False, "active": False}
        state["run_id"] = run_id
        return JSONResponse(state, headers=NO_CACHE_HEADERS)

    async def api_play(request) -> JSONResponse:
        """HTTP endpoint for Skydive / scripts to play a single note or melody."""
        if not _is_origin_allowed(request.headers.get("origin")):
            return JSONResponse({"ok": False, "error": "Origin not allowed"}, status_code=403)
        try:
            body = await request.json()
        except Exception:
            return JSONResponse({"ok": False, "error": "Invalid JSON"}, status_code=400)
        if not isinstance(body, dict):
            return JSONResponse({"ok": False, "error": "JSON body must be an object"}, status_code=400)
        if not robot.piano_mode:
            return JSONResponse({"ok": False, "error": "Enable Piano Mode first"}, status_code=409)
        notes = body.get("notes")
        if isinstance(notes, str):
            notes = [n for n in notes.replace(",", " ").split() if n]
        if not isinstance(notes, list) or not notes:
            return JSONResponse({"ok": False, "error": "Provide 'notes' list or string"}, status_code=400)
        bpm = _finite_float(body["bpm"], 95.0) if "bpm" in body else None
        raw_depth = body.get("depth_mm")
        depth_mm = None if raw_depth is None else _finite_float(raw_depth, 34.0)
        if len(notes) > 256:
            return JSONResponse({"ok": False, "error": "Max 256 notes per request"}, status_code=400)
        ok = robot.play_notes([str(n) for n in notes], bpm=bpm, depth_mm=depth_mm)
        status_code = 200 if ok else (400 if "INVALID NOTE" in robot.status_msg else 409)
        return JSONResponse(
            {
                "ok": ok,
                "queued": len(notes) if ok else 0,
                "queue_len": len(robot._piano_queue),
                "status": robot.status_msg,
            },
            status_code=status_code,
            headers=NO_CACHE_HEADERS,
        )

    async def api_closing(request) -> Response:
        # Sent via navigator.sendBeacon on pagehide so tab-close triggers promptly
        if request.query_params.get("run_id") == run_id and auto_close:
            robot.stop_motion()
            _schedule_auto_close(grace_s=close_grace_s)
        return Response(status_code=204)

    async def mjpeg_stream(request) -> Response:
        cam_name = request.path_params["cam_name"]
        if cam_name not in cameras.workers:
            return Response("Camera not found", status_code=404)

        async def generator():
            last_seq = 0
            worker = cameras.workers[cam_name]
            while not shutdown_event.is_set() and worker.enabled:
                if await request.is_disconnected():
                    break
                frame, last_seq = await asyncio.to_thread(
                    cameras.wait_next_frame, cam_name, last_seq, 0.4
                )
                if shutdown_event.is_set() or not worker.enabled:
                    break
                if frame:
                    yield (
                        b"--frame\r\n"
                        b"Content-Type: image/jpeg\r\n"
                        b"Content-Length: " + str(len(frame)).encode() + b"\r\n\r\n"
                        + frame
                        + b"\r\n"
                    )

        return StreamingResponse(
            generator(),
            media_type="multipart/x-mixed-replace; boundary=frame",
            headers=NO_CACHE_HEADERS,
        )

    def _handle_command(msg: dict[str, Any]) -> None:
        nonlocal cams_swapped
        cmd = msg.get("cmd")
        pre_state = robot.get_state() if session_logger is not None else None
        if cmd == "ik_step":
            robot.apply_ik_step(
                dx=_finite_float(msg.get("dx", 0.0)),
                dy=_finite_float(msg.get("dy", 0.0)),
                dz=_finite_float(msg.get("dz", 0.0)),
                dpitch=_finite_float(msg.get("dpitch", 0.0)),
                droll=_finite_float(msg.get("droll", 0.0)),
                dgrip=_finite_float(msg.get("dgrip", 0.0)),
                label=str(msg.get("label", ""))[:40],
            )
        elif cmd == "set_gripper":
            robot.set_gripper(_finite_float(msg.get("value", 50.0), 50.0), label=str(msg.get("label", ""))[:40])
        elif cmd == "park":
            robot.park()
        elif cmd == "stop":
            robot.stop_motion()
        elif cmd == "release_hold":
            robot.release_hold()
        elif cmd == "quit":
            robot.stop_motion()
            keep_rec = msg.get("keep_recording")
            if recorder is not None and isinstance(keep_rec, bool):
                recorder.finalize(keep=keep_rec)
                reason = "Quit requested (recording kept)" if keep_rec else "Quit requested (recording discarded)"
            else:
                reason = "Quit requested"
            _trigger_shutdown(reason)
        elif cmd == "set_torque":
            val = msg.get("enabled", True)
            if isinstance(val, bool):
                robot.set_torque(val)
        elif cmd == "set_step_level":
            robot.set_step_level(str(msg.get("level", "med")))
        elif cmd == "set_piano_mode":
            actual = robot.set_piano_mode(bool(msg.get("enabled", False)))
            save_settings({"piano_mode": actual})
        elif cmd == "piano_strike":
            key_type = "black" if str(msg.get("key_type", "white")).lower() == "black" else "white"
            raw_d = msg.get("depth_mm")
            depth_mm = None if raw_d is None else _finite_float(raw_d, 32.0 if key_type == "white" else 18.0)
            hold_ms = _finite_float(msg.get("hold_ms", 120.0), 120.0)
            robot.strike_key(key_type=key_type, depth_mm=depth_mm, hold_ms=hold_ms)
        elif cmd == "piano_calibrate":
            cal = robot.set_piano_calibration_point(str(msg.get("key", "")))
            save_settings({"piano_cal": cal, "piano_mode": robot.piano_mode})
        elif cmd == "piano_depth":
            key_type = "black" if str(msg.get("key_type", "white")).lower() == "black" else "white"
            robot.set_strike_depth_mm(_finite_float(msg.get("depth_mm", 32.0), 32.0), key_type=key_type)
            save_settings({"piano_cal": robot.piano_cal.to_dict()})
        elif cmd == "piano_goto":
            robot.move_to_piano_xyz(
                x_m=_finite_float(msg.get("x_m", 0.17)),
                y_m=_finite_float(msg.get("y_m", 0.0)),
                z_m=_finite_float(msg.get("z_m", 0.020)),
                pitch_deg=_finite_float(msg.get("pitch_deg", -85.0), -85.0),
            )
        elif cmd == "piano_play":
            notes = msg.get("notes")
            if isinstance(notes, str):
                notes = [n for n in notes.replace(",", " ").split() if n]
            if isinstance(notes, list) and notes:
                bpm = _finite_float(msg["bpm"], 95.0) if "bpm" in msg else None
                robot.play_notes([str(n) for n in notes[:64]], bpm=bpm)
        elif cmd == "swap_cam_labels":
            cams_swapped = not cams_swapped
            save_settings({"cams_swapped": cams_swapped})
        elif cmd == "rotate_cam":
            cam = str(msg.get("cam", ""))
            deg = cameras.rotate(cam)
            if cam in cameras.workers:
                save_settings({f"cam_rot_{cam}": deg})
        elif cmd == "set_cam_enabled":
            cam = str(msg.get("cam", ""))
            enabled = bool(msg.get("enabled", False))
            if cam in ("macbook", "iphone"):
                actual = cameras.set_enabled(cam, enabled)
                save_settings({"extra_cam_mode": cam if actual else "off"})
            elif cam in cameras.workers:
                cameras.set_enabled(cam, enabled)
        elif cmd == "set_extra_cam":
            target = str(msg.get("cam", "off"))
            if target not in ("off", "macbook", "iphone"):
                target = "off"
            for other in ("macbook", "iphone"):
                if other != target and other in cameras.workers:
                    cameras.set_enabled(other, False)
            if target == "off":
                save_settings({"extra_cam_mode": "off"})
            else:
                actual = cameras.set_enabled(target, True)
                save_settings({"extra_cam_mode": target if actual else "off"})
        elif cmd == "set_xy_yaw":
            yaw = _finite_float(msg.get("yaw_deg", 0.0)) % 360.0
            robot.set_xy_yaw(yaw)
            save_settings({"xy_yaw_deg": yaw})
        elif cmd == "set_z_floor":
            raw_z = msg.get("z_min_m")
            if raw_z == "here":
                val = robot.set_z_floor_here()
            elif raw_z is None:
                val = robot.set_z_floor(None)
            else:
                val = robot.set_z_floor(_finite_float(raw_z))
            save_settings({"z_min_m": val})

        if session_logger is not None or (recorder is not None and recorder.active):
            post_state = robot.get_state()
            if recorder is not None and recorder.active and cmd != "quit":
                recorder.record_command(msg, post_state)
            if session_logger is not None and pre_state is not None:
                moved = any(
                    abs(post_state["target_ee"][k] - pre_state["target_ee"][k]) > 0.2
                    for k in ("x_mm", "y_mm", "z_mm", "pitch_deg", "roll_deg", "grip_pct")
                )
                session_logger.log_event(
                    "cmd",
                    {
                        "msg": msg,
                        "step": post_state["step_level"],
                        "xy_yaw": post_state["xy_yaw_deg"],
                        "z_min_mm": post_state["z_min_mm"],
                        "status": post_state["status"],
                        "moved": moved,
                        "pre_ee": pre_state["ee"],
                        "pre_tgt": pre_state["target_ee"],
                        "post_tgt": post_state["target_ee"],
                        "pre_q": pre_state["joints"],
                        "post_tgt_q": post_state["target_joints"],
                        "cmd_q": post_state["cmd_joints"],
                        "trim_q": post_state["trim_joints"],
                        "goal_q": post_state["goal_joints"],
                        "push_mm": post_state["push_mm"],
                        "max_err_deg": post_state["max_err_deg"],
                    },
                )

    async def ws_endpoint(websocket: WebSocket) -> None:
        nonlocal ui_ever_connected
        if not _is_origin_allowed(websocket.headers.get("origin")):
            await websocket.close(code=1008)
            return

        await websocket.accept()
        is_ui_client = False
        push_now = asyncio.Event()

        async def sender() -> None:
            while not shutdown_event.is_set():
                state = robot.get_state()
                state["cameras"] = cameras.status()
                state["cams_swapped"] = cams_swapped
                state["recording"] = (
                    recorder.status() if recorder is not None else {"enabled": False, "active": False}
                )
                state["run_id"] = run_id
                await websocket.send_text(json.dumps(state))
                push_now.clear()
                try:
                    await asyncio.wait_for(push_now.wait(), timeout=1.0 / 25.0)
                except asyncio.TimeoutError:
                    pass

        send_task = asyncio.create_task(sender())
        try:
            while not shutdown_event.is_set():
                raw = await websocket.receive_text()
                try:
                    msg = json.loads(raw)
                    if not isinstance(msg, dict):
                        continue
                    if msg.get("cmd") == "hello" and msg.get("ui") is True:
                        client_run = msg.get("run_id")
                        if client_run is not None and client_run != run_id:
                            await websocket.close(code=4001)
                            return
                        if not is_ui_client:
                            is_ui_client = True
                            ui_clients.add(websocket)
                            ui_ever_connected = True
                            _cancel_close_timer()
                        continue
                    _handle_command(msg)
                    push_now.set()
                except Exception as exc:
                    logger.warning("Bad WS command %r: %s", raw, exc)
        except WebSocketDisconnect:
            pass
        finally:
            send_task.cancel()
            if is_ui_client:
                ui_clients.discard(websocket)
                if not ui_clients and not shutdown_event.is_set():
                    robot.stop_motion()
                    _schedule_auto_close()

    routes = [
        Route("/", index),
        Route("/api/state", api_state),
        Route("/api/play", api_play, methods=["POST"]),
        Route("/api/closing", api_closing, methods=["POST"]),
        Route("/stream/{cam_name}", mjpeg_stream),
        WebSocketRoute("/ws", ws_endpoint),
        Mount("/static", app=NoCacheStaticFiles(directory=str(STATIC_DIR)), name="static"),
    ]
    return Starlette(routes=routes, lifespan=lifespan)
