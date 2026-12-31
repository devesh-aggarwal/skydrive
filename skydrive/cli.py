"""CLI entrypoint for Skydrive."""

from __future__ import annotations

import argparse
import logging
import signal
import threading
import time
import webbrowser

import uvicorn

from .cameras import CameraManager, CameraSpec, detect_macbook_camera
from .robot import RobotConfig, RobotController
from .server import create_app
from .session_log import SessionLogger
from .settings import load_settings


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="skydrive",
        description="Utilitarian dual-camera IK teleop server for OpenAI Skydive + Hiwonder SO-ARM101.",
    )
    p.add_argument("--port", default="/dev/cu.usbmodem5CE51163111", help="Follower arm serial port")
    p.add_argument("--robot-id", default="my_awesome_follower_arm", help="LeRobot follower calibration ID")
    p.add_argument("--fixed-cam", default="0", help="OpenCV index or path for overhead fixed camera")
    p.add_argument("--handeye-cam", default="1", help="OpenCV index or path for hand-eye camera")
    p.add_argument(
        "--macbook-cam",
        default=None,
        help="Optional OpenCV index or path for built-in MacBook camera (default: auto-detect, 'none' to disable)",
    )
    p.add_argument("--width", type=int, default=640, help="Camera capture width")
    p.add_argument("--height", type=int, default=480, help="Camera capture height")
    p.add_argument("--fps", type=int, default=30, help="Camera capture FPS")
    p.add_argument("--z-min", type=float, default=None, help="Optional minimum Z floor in meters (default: off)")
    p.add_argument("--xy-yaw", type=float, default=None, help="Rotate WASD XY plane (degrees: 0, 90, 180, 270)")
    p.add_argument("--host", default="127.0.0.1", help="HTTP bind host")
    p.add_argument("--http-port", type=int, default=8420, help="HTTP bind port")
    p.add_argument("--mock", action="store_true", help="Run in simulation mode without robot or cameras")
    p.add_argument("--no-cameras", action="store_true", help="Connect to robot without opening cameras")
    p.add_argument("--no-browser", action="store_true", help="Do not automatically open the browser on startup")
    p.add_argument("--keep-alive", action="store_true", help="Keep server running after the browser tab is closed")
    p.add_argument("--no-park", action="store_true", help="Skip graceful park motion before torque-off on exit")
    return p


def _parse_cam_id(raw: str) -> int | str:
    return int(raw) if raw.isdigit() else raw


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = build_parser().parse_args(argv)

    saved = load_settings()
    xy_yaw = float(saved.get("xy_yaw_deg", 0.0)) if args.xy_yaw is None else float(args.xy_yaw)
    z_min_saved = saved.get("z_min_m", None)
    z_min = (None if z_min_saved is None else float(z_min_saved)) if args.z_min is None else float(args.z_min)
    fixed_rot = int(saved.get("cam_rot_fixed", 0)) % 360
    handeye_rot = int(saved.get("cam_rot_handeye", 0)) % 360
    macbook_rot = int(saved.get("cam_rot_macbook", 0)) % 360
    macbook_enabled = bool(saved.get("macbook_cam_enabled", False))

    robot_cfg = RobotConfig(
        port=args.port,
        robot_id=args.robot_id,
        mock=args.mock,
        z_min_m=z_min,
        xy_yaw_deg=xy_yaw,
        park_on_exit=not args.no_park,
    )
    robot = RobotController(robot_cfg)

    cam_specs = [
        CameraSpec("fixed", _parse_cam_id(args.fixed_cam), args.width, args.height, args.fps, rotation_deg=fixed_rot),
        CameraSpec(
            "handeye", _parse_cam_id(args.handeye_cam), args.width, args.height, args.fps, rotation_deg=handeye_rot
        ),
    ]
    if args.macbook_cam != "none":
        if args.macbook_cam is not None:
            cam_specs.append(
                CameraSpec(
                    "macbook",
                    _parse_cam_id(args.macbook_cam),
                    args.width,
                    args.height,
                    args.fps,
                    rotation_deg=macbook_rot,
                    enabled=macbook_enabled,
                    device_label="MacBook Camera",
                )
            )
        elif args.mock or args.no_cameras:
            cam_specs.append(
                CameraSpec(
                    "macbook",
                    2,
                    args.width,
                    args.height,
                    args.fps,
                    rotation_deg=macbook_rot,
                    enabled=macbook_enabled,
                    device_label="MacBook Camera (Sim)",
                )
            )
        else:
            detected = detect_macbook_camera()
            if detected is not None:
                mb_idx, mb_label = detected
                cam_specs.append(
                    CameraSpec(
                        "macbook",
                        mb_idx,
                        args.width,
                        args.height,
                        args.fps,
                        rotation_deg=macbook_rot,
                        enabled=macbook_enabled,
                        device_label=mb_label,
                    )
                )
    cameras = CameraManager(cam_specs, mock=(args.mock or args.no_cameras))
    # Pre-open cameras on the main thread so macOS AVFoundation auth works cleanly
    cameras.preopen()

    server_holder: list[uvicorn.Server] = []

    def request_shutdown() -> None:
        if server_holder:
            server_holder[0].should_exit = True

    session_logger = SessionLogger(enabled=not args.mock)
    app = create_app(
        robot,
        cameras,
        auto_close=not args.keep_alive,
        on_browser_close=request_shutdown,
        session_logger=session_logger,
    )

    config = uvicorn.Config(
        app,
        host=args.host,
        port=args.http_port,
        log_level="warning",
        timeout_graceful_shutdown=3,
    )
    server = uvicorn.Server(config)
    server_holder.append(server)

    # Also park gracefully if the terminal window is closed (SIGHUP)
    if hasattr(signal, "SIGHUP"):
        signal.signal(signal.SIGHUP, lambda _sig, _frame: request_shutdown())

    url = f"http://{args.host}:{args.http_port}"
    print(f"\n  SKYDRIVE running at {url}")
    if session_logger.path is not None:
        print(f"  Move log: {session_logger.path}\n")
    else:
        print()

    if not args.no_browser:
        def _open_when_ready() -> None:
            deadline = time.monotonic() + 10.0
            while not server.started and not server.should_exit and time.monotonic() < deadline:
                time.sleep(0.05)
            if server.started and not server.should_exit:
                webbrowser.open(url)

        threading.Thread(target=_open_when_ready, name="skydrive-browser", daemon=True).start()

    try:
        server.run()
    except KeyboardInterrupt:
        pass
    finally:
        cameras.stop()
        robot.disconnect()
        session_logger.close()


if __name__ == "__main__":
    main()
