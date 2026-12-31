"""CLI entrypoint for Skydrive."""

from __future__ import annotations

import argparse
import logging

import uvicorn

from .cameras import CameraManager, CameraSpec
from .robot import RobotConfig, RobotController
from .server import create_app


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="skydrive",
        description="Utilitarian dual-camera IK teleop server for OpenAI Skydive + Hiwonder SO-ARM101.",
    )
    p.add_argument("--port", default="/dev/cu.usbmodem5CE51163111", help="Follower arm serial port")
    p.add_argument("--robot-id", default="my_awesome_follower_arm", help="LeRobot follower calibration ID")
    p.add_argument("--fixed-cam", default="0", help="OpenCV index or path for overhead fixed camera")
    p.add_argument("--handeye-cam", default="1", help="OpenCV index or path for hand-eye camera")
    p.add_argument("--width", type=int, default=640, help="Camera capture width")
    p.add_argument("--height", type=int, default=480, help="Camera capture height")
    p.add_argument("--fps", type=int, default=30, help="Camera capture FPS")
    p.add_argument("--z-min", type=float, default=0.015, help="Minimum safe Z height in meters")
    p.add_argument("--xy-yaw", type=float, default=0.0, help="Rotate WASD XY plane (degrees: 0, 90, 180, 270)")
    p.add_argument("--host", default="127.0.0.1", help="HTTP bind host")
    p.add_argument("--http-port", type=int, default=8420, help="HTTP bind port")
    p.add_argument("--mock", action="store_true", help="Run in simulation mode without robot or cameras")
    p.add_argument("--no-cameras", action="store_true", help="Connect to robot without opening cameras")
    return p


def _parse_cam_id(raw: str) -> int | str:
    return int(raw) if raw.isdigit() else raw


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = build_parser().parse_args(argv)

    robot_cfg = RobotConfig(
        port=args.port,
        robot_id=args.robot_id,
        mock=args.mock,
        z_min_m=args.z_min,
        xy_yaw_deg=args.xy_yaw,
    )
    robot = RobotController(robot_cfg)

    cam_specs = [
        CameraSpec("fixed", _parse_cam_id(args.fixed_cam), args.width, args.height, args.fps),
        CameraSpec("handeye", _parse_cam_id(args.handeye_cam), args.width, args.height, args.fps),
    ]
    cameras = CameraManager(cam_specs, mock=(args.mock or args.no_cameras))
    app = create_app(robot, cameras)

    print(f"\n  SKYDRIVE running at http://{args.host}:{args.http_port}\n")
    uvicorn.run(app, host=args.host, port=args.http_port, log_level="warning")


if __name__ == "__main__":
    main()
