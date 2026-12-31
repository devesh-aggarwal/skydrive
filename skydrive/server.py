"""Starlette web server providing dual MJPEG camera streams and WebSocket robot control."""

from __future__ import annotations

import asyncio
import json
import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from starlette.applications import Starlette
from starlette.responses import FileResponse, JSONResponse, Response, StreamingResponse
from starlette.routing import Mount, Route, WebSocketRoute
from starlette.staticfiles import StaticFiles
from starlette.websockets import WebSocket, WebSocketDisconnect

from .cameras import CameraManager
from .robot import RobotController

logger = logging.getLogger(__name__)
STATIC_DIR = Path(__file__).resolve().parent / "static"


def create_app(robot: RobotController, cameras: CameraManager) -> Starlette:
    @asynccontextmanager
    async def lifespan(_app: Starlette):
        cameras.start()
        try:
            robot.connect()
        except Exception as exc:
            logger.exception("Robot failed to connect on startup: %s", exc)
            robot.status_msg = f"CONNECT ERR: {exc}"
        try:
            yield
        finally:
            robot.disconnect()
            cameras.stop()

    async def index(_request) -> Response:
        return FileResponse(STATIC_DIR / "index.html")

    async def api_state(_request) -> JSONResponse:
        state = robot.get_state()
        state["cameras"] = cameras.status()
        return JSONResponse(state)

    async def mjpeg_stream(request) -> Response:
        cam_name = request.path_params["cam_name"]
        if cam_name not in cameras.workers:
            return Response("Camera not found", status_code=404)

        async def generator():
            while True:
                if await request.is_disconnected():
                    break
                frame = cameras.get_jpeg(cam_name)
                if frame:
                    yield (
                        b"--frame\r\n"
                        b"Content-Type: image/jpeg\r\n"
                        b"Content-Length: " + str(len(frame)).encode() + b"\r\n\r\n"
                        + frame
                        + b"\r\n"
                    )
                await asyncio.sleep(1.0 / 25.0)

        return StreamingResponse(
            generator(),
            media_type="multipart/x-mixed-replace; boundary=frame",
            headers={"Cache-Control": "no-cache, no-store, must-revalidate"},
        )

    def _handle_command(msg: dict[str, Any]) -> None:
        cmd = msg.get("cmd")
        if cmd == "ik_step":
            robot.apply_ik_step(
                dx=float(msg.get("dx", 0.0)),
                dy=float(msg.get("dy", 0.0)),
                dz=float(msg.get("dz", 0.0)),
                dpitch=float(msg.get("dpitch", 0.0)),
                droll=float(msg.get("droll", 0.0)),
                dgrip=float(msg.get("dgrip", 0.0)),
                label=str(msg.get("label", "")),
            )
        elif cmd == "joint_step":
            robot.apply_joint_step(
                joint=str(msg.get("joint", "")),
                direction=float(msg.get("dir", 0.0)),
                label=str(msg.get("label", "")),
            )
        elif cmd == "set_gripper":
            robot.set_gripper(float(msg.get("value", 50.0)), label=str(msg.get("label", "")))
        elif cmd == "home":
            robot.go_home()
        elif cmd == "stop":
            robot.stop_motion()
        elif cmd == "set_torque":
            robot.set_torque(bool(msg.get("enabled", True)))
        elif cmd == "set_mode":
            robot.set_mode(str(msg.get("mode", "ik")))
        elif cmd == "set_step_level":
            robot.set_step_level(str(msg.get("level", "med")))
        elif cmd == "rotate_cam":
            cameras.rotate(str(msg.get("cam", "")))
        elif cmd == "set_xy_yaw":
            robot.set_xy_yaw(float(msg.get("yaw_deg", 0.0)))

    async def ws_endpoint(websocket: WebSocket) -> None:
        await websocket.accept()

        async def sender() -> None:
            while True:
                state = robot.get_state()
                state["cameras"] = cameras.status()
                await websocket.send_text(json.dumps(state))
                await asyncio.sleep(1.0 / 15.0)

        send_task = asyncio.create_task(sender())
        try:
            while True:
                raw = await websocket.receive_text()
                try:
                    msg = json.loads(raw)
                    if isinstance(msg, dict):
                        _handle_command(msg)
                except Exception as exc:
                    logger.warning("Bad WS command %r: %s", raw, exc)
        except WebSocketDisconnect:
            pass
        finally:
            send_task.cancel()

    routes = [
        Route("/", index),
        Route("/api/state", api_state),
        Route("/stream/{cam_name}", mjpeg_stream),
        WebSocketRoute("/ws", ws_endpoint),
        Mount("/static", app=StaticFiles(directory=str(STATIC_DIR)), name="static"),
    ]
    return Starlette(routes=routes, lifespan=lifespan)
