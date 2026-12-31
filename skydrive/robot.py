"""Robot controller wrapping LeRobot SO101Follower with IK + Joint teleop and safety limits."""

from __future__ import annotations

import logging
import math
import threading
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .kinematics import ALL_JOINTS, ARM_JOINTS, SO101Kinematics

logger = logging.getLogger(__name__)

# Safe neutral hovering pose above the workspace (deg for joints 0..4, 0..100 for gripper)
HOME_Q = np.array([0.0, -30.0, 30.0, 60.0, 0.0, 50.0], dtype=np.float64)

STEP_PRESETS: dict[str, dict[str, float]] = {
    "fine": {"xyz_m": 0.005, "pitch_deg": 3.0, "roll_deg": 5.0, "grip": 5.0, "joint_deg": 2.5},
    "med": {"xyz_m": 0.015, "pitch_deg": 8.0, "roll_deg": 15.0, "grip": 12.0, "joint_deg": 7.0},
    "coarse": {"xyz_m": 0.035, "pitch_deg": 16.0, "roll_deg": 30.0, "grip": 25.0, "joint_deg": 15.0},
}


@dataclass
class RobotConfig:
    port: str = "/dev/cu.usbmodem5CE51163111"
    robot_id: str = "my_awesome_follower_arm"
    mock: bool = False
    z_min_m: float = 0.015
    r_min_m: float = 0.075
    r_max_m: float = 0.385
    max_deg_per_tick: float = 4.0
    control_hz: float = 30.0
    xy_yaw_deg: float = 0.0


@dataclass
class RobotController:
    cfg: RobotConfig
    kin: SO101Kinematics = field(default_factory=SO101Kinematics)

    def __post_init__(self) -> None:
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._robot: Any = None

        self.connected: bool = False
        self.torque_enabled: bool = True
        self.mode: str = "ik"  # "ik" | "joint"
        self.step_level: str = "med"  # "fine" | "med" | "coarse"
        self.xy_yaw_deg: float = float(self.cfg.xy_yaw_deg)
        self.status_msg: str = "INIT"

        self.present_q: np.ndarray = HOME_Q.copy()
        self.target_q: np.ndarray = HOME_Q.copy()
        self.target_ee: dict[str, float] = self.kin.ee_state(HOME_Q[:5])
        self.last_action: str = ""
        self.last_action_ts: float = 0.0

    def connect(self) -> None:
        if self.cfg.mock:
            with self._lock:
                self.connected = True
                self.torque_enabled = True
                self.present_q = HOME_Q.copy()
                self.target_q = HOME_Q.copy()
                self.target_ee = self.kin.ee_state(self.present_q[:5])
                self.status_msg = "SIM READY"
            self._start_loop()
            return

        from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig

        r_cfg = SO101FollowerConfig(
            port=self.cfg.port,
            id=self.cfg.robot_id,
            use_degrees=True,
            disable_torque_on_disconnect=True,
            max_relative_target=15.0,
        )
        robot = SO101Follower(r_cfg)
        robot.connect(calibrate=False)
        pos = robot.bus.sync_read("Present_Position", num_retry=3)
        q = np.array([float(pos[j]) for j in ALL_JOINTS], dtype=np.float64)

        with self._lock:
            self._robot = robot
            self.connected = True
            self.torque_enabled = True
            self.present_q = q.copy()
            self.target_q = q.copy()
            self.target_ee = self.kin.ee_state(q[:5])
            self.status_msg = "LIVE"
        self._start_loop()

    def _start_loop(self) -> None:
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._control_loop, name="skydrive-robot", daemon=True)
        self._thread.start()

    def disconnect(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        if self._robot is not None:
            try:
                self._robot.disconnect()
            except Exception as exc:
                logger.warning("Error disconnecting robot: %s", exc)
            self._robot = None
        with self._lock:
            self.connected = False
            self.status_msg = "OFFLINE"

    def _control_loop(self) -> None:
        dt = 1.0 / max(self.cfg.control_hz, 5.0)
        while not self._stop_event.is_set():
            t0 = time.perf_counter()
            try:
                self._tick()
            except Exception as exc:
                logger.exception("Robot control tick failed: %s", exc)
                with self._lock:
                    self.status_msg = f"ERR: {exc}"
            elapsed = time.perf_counter() - t0
            sleep_s = dt - elapsed
            if sleep_s > 0:
                time.sleep(sleep_s)

    def _tick(self) -> None:
        with self._lock:
            if not self.connected:
                return
            torque = self.torque_enabled
            tgt = self.target_q.copy()
            cur = self.present_q.copy()

        if self.cfg.mock:
            if torque:
                diff = tgt - cur
                step = np.clip(diff, -self.cfg.max_deg_per_tick, self.cfg.max_deg_per_tick)
                new_q = cur + step
                with self._lock:
                    self.present_q = new_q
            return

        # Real hardware read
        pos = self._robot.bus.sync_read("Present_Position", num_retry=2)
        measured = np.array([float(pos[j]) for j in ALL_JOINTS], dtype=np.float64)

        if torque:
            # Smoothly approach target_q with per-tick velocity cap
            diff = tgt - measured
            max_step = np.array([self.cfg.max_deg_per_tick] * 5 + [8.0], dtype=np.float64)
            cmd = measured + np.clip(diff, -max_step, max_step)
            action = {f"{j}.pos": float(cmd[i]) for i, j in enumerate(ALL_JOINTS)}
            self._robot.send_action(action)
            with self._lock:
                self.present_q = measured
        else:
            # Torque disabled: continuously mirror manual pose
            with self._lock:
                self.present_q = measured
                self.target_q = measured.copy()
                self.target_ee = self.kin.ee_state(measured[:5])

    def _rotate_xy(self, dx: float, dy: float) -> tuple[float, float]:
        rad = math.radians(self.xy_yaw_deg)
        c, s = math.cos(rad), math.sin(rad)
        return dx * c - dy * s, dx * s + dy * c

    def apply_ik_step(
        self,
        dx: float = 0.0,
        dy: float = 0.0,
        dz: float = 0.0,
        dpitch: float = 0.0,
        droll: float = 0.0,
        dgrip: float = 0.0,
        label: str = "",
    ) -> None:
        with self._lock:
            if not self.connected or not self.torque_enabled:
                self.status_msg = "TORQUE OFF"
                return
            preset = STEP_PRESETS[self.step_level]
            rx, ry = self._rotate_xy(dx * preset["xyz_m"], dy * preset["xyz_m"])

            tx = self.target_ee["x"] + rx
            ty = self.target_ee["y"] + ry
            tz = self.target_ee["z"] + dz * preset["xyz_m"]
            tpitch = float(np.clip(self.target_ee["pitch_deg"] + dpitch * preset["pitch_deg"], -89.0, 45.0))
            troll = float(
                np.clip(
                    self.target_ee["roll_deg"] + droll * preset["roll_deg"],
                    self.kin.lower_deg[4],
                    self.kin.upper_deg[4],
                )
            )
            tgrip = float(np.clip(self.target_q[5] + dgrip * preset["grip"], 0.0, 100.0))

            # Workspace safety clamp
            clamped = False
            if tz < self.cfg.z_min_m:
                tz = self.cfg.z_min_m
                clamped = True
            r_xy = math.hypot(tx, ty)
            if r_xy < self.cfg.r_min_m and r_xy > 1e-6:
                scale = self.cfg.r_min_m / r_xy
                tx *= scale
                ty *= scale
                clamped = True
            elif r_xy > self.cfg.r_max_m:
                scale = self.cfg.r_max_m / r_xy
                tx *= scale
                ty *= scale
                clamped = True

            # Only run IK if position/pitch/roll actually changed
            if any(v != 0.0 for v in (dx, dy, dz, dpitch, droll)):
                q_sol, ok, err_m = self.kin.solve_ik(
                    self.target_q[:5],
                    np.array([tx, ty, tz], dtype=np.float64),
                    target_pitch_deg=tpitch,
                    target_roll_deg=troll,
                )
                if ok or err_m < 0.012:
                    self.target_q[:5] = q_sol
                    self.target_ee = self.kin.ee_state(q_sol)
                    self.status_msg = "CLAMPED" if clamped else ("LIMIT" if not ok else "OK")
                else:
                    # Do not update target_ee into unreachable space
                    self.status_msg = "REACH LIMIT"
            else:
                self.status_msg = "OK"

            self.target_q[5] = tgrip
            if label:
                self.last_action = label
                self.last_action_ts = time.time()

    def apply_joint_step(self, joint: str, direction: float, label: str = "") -> None:
        if joint not in ALL_JOINTS:
            return
        idx = ALL_JOINTS.index(joint)
        with self._lock:
            if not self.connected or not self.torque_enabled:
                self.status_msg = "TORQUE OFF"
                return
            preset = STEP_PRESETS[self.step_level]
            if idx == 5:
                self.target_q[5] = float(np.clip(self.target_q[5] + direction * preset["grip"], 0.0, 100.0))
            else:
                step = direction * preset["joint_deg"]
                self.target_q[idx] = float(
                    np.clip(self.target_q[idx] + step, self.kin.lower_deg[idx], self.kin.upper_deg[idx])
                )
                self.target_ee = self.kin.ee_state(self.target_q[:5])
            self.status_msg = "OK"
            if label:
                self.last_action = label
                self.last_action_ts = time.time()

    def set_gripper(self, value: float, label: str = "") -> None:
        with self._lock:
            if not self.connected or not self.torque_enabled:
                self.status_msg = "TORQUE OFF"
                return
            self.target_q[5] = float(np.clip(value, 0.0, 100.0))
            self.status_msg = "OK"
            if label:
                self.last_action = label
                self.last_action_ts = time.time()

    def go_home(self) -> None:
        with self._lock:
            if not self.connected or not self.torque_enabled:
                self.status_msg = "TORQUE OFF"
                return
            self.target_q = HOME_Q.copy()
            self.target_ee = self.kin.ee_state(self.target_q[:5])
            self.status_msg = "HOMING"
            self.last_action = "HOME"
            self.last_action_ts = time.time()

    def stop_motion(self) -> None:
        with self._lock:
            self.target_q = self.present_q.copy()
            self.target_ee = self.kin.ee_state(self.present_q[:5])
            self.status_msg = "STOPPED"
            self.last_action = "STOP"
            self.last_action_ts = time.time()

    def set_torque(self, enabled: bool) -> None:
        with self._lock:
            if not self.connected:
                return
            self.torque_enabled = bool(enabled)
            if not self.cfg.mock and self._robot is not None:
                if enabled:
                    self._robot.bus.enable_torque()
                else:
                    self._robot.bus.disable_torque()
            self.target_q = self.present_q.copy()
            self.target_ee = self.kin.ee_state(self.present_q[:5])
            self.status_msg = "LIVE" if enabled else "TORQUE OFF"

    def set_mode(self, mode: str) -> None:
        if mode not in ("ik", "joint"):
            return
        with self._lock:
            self.mode = mode
            self.target_ee = self.kin.ee_state(self.target_q[:5])

    def set_step_level(self, level: str) -> None:
        if level not in STEP_PRESETS:
            return
        with self._lock:
            self.step_level = level

    def set_xy_yaw(self, yaw_deg: float) -> None:
        with self._lock:
            self.xy_yaw_deg = float(yaw_deg) % 360.0

    def get_state(self) -> dict[str, Any]:
        with self._lock:
            cur_ee = self.kin.ee_state(self.present_q[:5])
            return {
                "connected": self.connected,
                "mock": self.cfg.mock,
                "torque": self.torque_enabled,
                "mode": self.mode,
                "step_level": self.step_level,
                "step_preset": STEP_PRESETS[self.step_level],
                "xy_yaw_deg": self.xy_yaw_deg,
                "status": self.status_msg,
                "last_action": self.last_action,
                "ee": {
                    "x_mm": round(cur_ee["x"] * 1000.0, 1),
                    "y_mm": round(cur_ee["y"] * 1000.0, 1),
                    "z_mm": round(cur_ee["z"] * 1000.0, 1),
                    "pitch_deg": round(cur_ee["pitch_deg"], 1),
                    "roll_deg": round(cur_ee["roll_deg"], 1),
                    "grip_pct": round(float(self.present_q[5]), 1),
                },
                "joints": {j: round(float(self.present_q[i]), 1) for i, j in enumerate(ALL_JOINTS)},
            }
