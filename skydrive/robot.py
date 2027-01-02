"""Robot controller wrapping LeRobot SO101Follower with 50 Hz Cartesian IK + Joint teleop."""

from __future__ import annotations

import logging
import math
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .kinematics import ALL_JOINTS, ARM_JOINTS, SO101Kinematics
from .piano import (
    PIANO_V2_TOOL_OFFSET_M,
    PIANO_VERTICAL_PITCH_DEG,
    PIANO_WRIST_ROLL_OFFSET_DEG,
    PianoCalibration,
)

logger = logging.getLogger(__name__)

# Safe neutral hovering pose above the workspace (deg for joints 0..4, 0..100 for gripper)
HOME_Q = np.array([0.0, -30.0, 30.0, 60.0, 0.0, 50.0], dtype=np.float64)

# Retracted-back, zero-swing-forward park pose: arm folded behind the base
# (v2 tip at x=-133mm, z=+396mm, shoulder_lift=-85 deg — 18 deg clear of the -103 deg
# rear mechanical hardstop so shoulder_lift never trips STS3215 overload protection!).
PARK_Q = np.array([0.0, -85.0, -85.0, 90.0, 0.0, 50.0], dtype=np.float64)

STEP_PRESETS: dict[str, dict[str, float]] = {
    "fine": {"xyz_m": 0.003, "pitch_deg": 2.0, "roll_deg": 3.5, "grip": 3.0},
    "med": {"xyz_m": 0.009, "pitch_deg": 5.0, "roll_deg": 10.0, "grip": 8.0},
}

# Max allowed lead of commanded setpoint ahead of measured position (deg).
# Must be large enough for P=16 servos to overcome gravity on shoulder_lift/elbow_flex,
# while still bounding impact energy if the arm hits an obstacle.
MAX_LEAD_DEG = np.array([14.0, 16.0, 14.0, 12.0, 12.0, 22.0], dtype=np.float64)

# Max clamped gravity-droop integral trim (deg) per joint.
# Only pitch-plane joints (shoulder_lift, elbow_flex, wrist_flex) carry gravity load;
# pan and wrist_roll have zero gravity trim so they never hunt.
MAX_TRIM_DEG = np.array([0.0, 6.0, 5.0, 3.0, 0.0, 0.0], dtype=np.float64)

# Deadband (deg) around cmd_q where gravity trim stops integrating, eliminating
# stick-slip hunting / jitter against STS3215 servo stiction after many moves.
TRIM_DEADBAND_DEG = 1.2

# Minimum Goal_Position change (deg) required to write to the bus while settled.
GOAL_WRITE_DEADBAND_DEG = 0.20

# Keep elbow_flex above straight-arm flip singularity (~-76 deg in so101_new_calib.urdf)
# during Cartesian IK so the arm never flips branches and stalls.
ELBOW_MIN_CARTESIAN_DEG = -76.0

# Per-joint Piano Mode Torque_Limit caps (0..1000):
# - Lateral joints (shoulder_pan, wrist_roll) capped at 450 to protect keys from sideways drag.
# - Pitch-plane lifting joints (shoulder_lift, elbow_flex, wrist_flex) set to 850/850/700 so the
#   arm always has ample torque to lift cleanly against gravity on every strike rebound!
PIANO_TORQUE_LIMITS: dict[str, int] = {
    "shoulder_pan": 450,
    "shoulder_lift": 850,
    "elbow_flex": 850,
    "wrist_flex": 700,
    "wrist_roll": 450,
    "gripper": 500,
}


def _sync_slew(cmd_q: np.ndarray, tgt_q: np.ndarray, max_step: np.ndarray) -> np.ndarray:
    """Proportionally slew all 5 arm joints so they start and finish together (no mid-move dip)."""
    d = tgt_q - cmd_q
    ratios = np.abs(d[:5]) / np.maximum(max_step[:5], 1e-6)
    max_ratio = float(np.max(ratios))
    out = cmd_q.copy()
    if max_ratio > 1.0:
        out[:5] += d[:5] / max_ratio
    else:
        out[:5] = tgt_q[:5]
    out[5] += float(np.clip(d[5], -max_step[5], max_step[5]))
    return out


@dataclass
class RobotConfig:
    port: str = "/dev/cu.usbmodem5CE51163111"
    robot_id: str = "my_awesome_follower_arm"
    mock: bool = False
    z_min_m: float | None = None  # None = no digital floor (rely on physical contact guard + optional UI calibration)
    r_min_m: float = 0.025  # Tiny center-column singularity guard only; URDF joint limits define outer reach
    max_deg_per_sec: float = 110.0
    max_lin_m_per_sec: float = 0.22
    max_pitch_deg_per_sec: float = 85.0
    max_roll_deg_per_sec: float = 130.0
    park_deg_per_sec: float = 50.0
    control_hz: float = 80.0
    xy_yaw_deg: float = 0.0
    park_on_exit: bool = True


@dataclass
class RobotController:
    cfg: RobotConfig
    kin: SO101Kinematics = field(default_factory=SO101Kinematics)

    def __post_init__(self) -> None:
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._wake_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._robot: Any = None
        self._disconnect_lock = threading.Lock()

        self.connected: bool = False
        self.torque_enabled: bool = True
        self.step_level: str = "med"  # "fine" | "med"
        self.xy_yaw_deg: float = float(self.cfg.xy_yaw_deg)
        self.z_min_m: float | None = self.cfg.z_min_m
        self.status_msg: str = "INIT"

        self.present_q: np.ndarray = HOME_Q.copy()
        self._prev_measured_q: np.ndarray = HOME_Q.copy()
        self._meas_vel_deg_s: np.ndarray = np.zeros(6, dtype=np.float64)
        self._smooth_vel_deg_s: np.ndarray = np.zeros(6, dtype=np.float64)
        self.target_q: np.ndarray = HOME_Q.copy()
        self.cmd_q: np.ndarray = HOME_Q.copy()
        self.trim_q: np.ndarray = np.zeros(6, dtype=np.float64)
        self._last_written_goal_q: np.ndarray | None = None
        self.cmd_ee: dict[str, float] = self.kin.ee_state(HOME_Q[:5])
        self.target_ee: dict[str, float] = self.kin.ee_state(HOME_Q[:5])
        self._locked_z_m: float = float(self.target_ee["z"])
        self._interp_space: str = "joint"  # "cartesian" | "joint"
        self._vel_ramp: float = 0.0
        self._cmd_epoch: int = 0
        self.last_action: str = ""
        self.last_action_ts: float = 0.0

        self._pending_torque: bool | None = None
        self._pending_p_coeff: int | None = None
        self._shutting_down: bool = False
        self._parking: bool = False
        self._slew_rate_deg_s: float = float(self.cfg.max_deg_per_sec)
        self._lin_speed_m_s: float = float(self.cfg.max_lin_m_per_sec)
        self._faulted: bool = False
        self._consec_errors: int = 0
        self._last_tick_ms: float = 0.0
        self._actual_hz: float = 0.0
        self._last_loop_ts: float = 0.0

        # Piano mode state (v2 finger tool offset, key-square wrist_roll, 2-key calibration, crisp STRIKE)
        self.piano_mode: bool = False
        self.piano_cal: PianoCalibration = PianoCalibration()
        self._piano_cancel = threading.Event()
        self._piano_thread: threading.Thread | None = None
        self._piano_playing: bool = False
        self._piano_draining_queue: bool = False
        self._piano_queue: deque[tuple[str, np.ndarray | None, float, float]] = deque(maxlen=256)
        self._piano_current_note: str = ""
        self._piano_notes_played: int = 0
        self._piano_last_error: str = ""
        self._freeze_trim: bool = False
        self._strike_timeouts = 0
        self._cool_parked: bool = False
        self._pending_cool_park: bool | None = None
        self._last_diag_ts: float = 0.0
        self._servo_temps: dict[str, int] = {}
        self._servo_hw_status: dict[str, int] = {}
        self._max_temp_c: int = 0

    def connect(self) -> None:
        self._shutting_down = False
        self._parking = False
        self._faulted = False
        self._consec_errors = 0
        self._slew_rate_deg_s = float(self.cfg.max_deg_per_sec)
        self._vel_ramp = 0.0

        if self.cfg.mock:
            with self._lock:
                self.connected = True
                self.torque_enabled = True
                self.present_q = HOME_Q.copy()
                self._prev_measured_q = HOME_Q.copy()
                self._meas_vel_deg_s = np.zeros(6, dtype=np.float64)
                self._smooth_vel_deg_s = np.zeros(6, dtype=np.float64)
                self.target_q = HOME_Q.copy()
                self.cmd_q = HOME_Q.copy()
                self.trim_q = np.zeros(6, dtype=np.float64)
                ee = self.kin.ee_state(self.present_q[:5])
                self.cmd_ee = ee.copy()
                self.target_ee = ee.copy()
                self._locked_z_m = float(ee["z"])
                self._interp_space = "joint"
                self._cmd_epoch += 1
                self.status_msg = "SIM READY"
            self._start_loop()
            return

        from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig

        r_cfg = SO101FollowerConfig(
            port=self.cfg.port,
            id=self.cfg.robot_id,
            use_degrees=True,
            disable_torque_on_disconnect=True,
            max_relative_target=None,  # Enforced directly via MAX_LEAD_DEG in _tick()
        )
        robot = SO101Follower(r_cfg)
        robot.connect(calibrate=False)
        try:
            pos = robot.bus.sync_read("Present_Position", num_retry=3)
            q = np.array([float(pos[j]) for j in ALL_JOINTS], dtype=np.float64)
            # Clear any latched STS3215 overload protection on arm joints before enabling torque
            try:
                robot.bus.disable_torque(list(ARM_JOINTS))
                time.sleep(0.04)
            except Exception:
                pass
            self._restore_torque_limits(robot, piano_mode=self.piano_mode)
            robot.bus.sync_write("Goal_Position", {j: float(q[i]) for i, j in enumerate(ALL_JOINTS)})
            robot.bus.enable_torque()
        except Exception:
            try:
                robot.disconnect()
            except Exception:
                pass
            raise

        with self._lock:
            self._robot = robot
            self.connected = True
            self.torque_enabled = True
            self.present_q = q.copy()
            self._prev_measured_q = q.copy()
            self._meas_vel_deg_s = np.zeros(6, dtype=np.float64)
            self._smooth_vel_deg_s = np.zeros(6, dtype=np.float64)
            self.target_q = q.copy()
            self.cmd_q = q.copy()
            self.trim_q = np.zeros(6, dtype=np.float64)
            self._last_written_goal_q = q.copy()
            ee = self.kin.ee_state(q[:5])
            self.cmd_ee = ee.copy()
            self.target_ee = ee.copy()
            self._locked_z_m = float(ee["z"])
            self._interp_space = "joint"
            self._cmd_epoch += 1
            self.status_msg = "LIVE"
        self._start_loop()

    @staticmethod
    def _restore_torque_limits(robot: Any, piano_mode: bool = False) -> None:
        try:
            p_val = 28 if piano_mode else 16
            for motor in ALL_JOINTS:
                limit = PIANO_TORQUE_LIMITS[motor] if piano_mode else (500 if motor == "gripper" else 1000)
                robot.bus.write("Torque_Limit", motor, limit)
            for motor in ("shoulder_lift", "elbow_flex", "wrist_flex"):
                robot.bus.write("P_Coefficient", motor, p_val)
        except Exception as exc:
            logger.warning("Could not restore Torque_Limit/P_Coefficient: %s", exc)

    def _start_loop(self) -> None:
        self._stop_event.clear()
        self._last_loop_ts = time.perf_counter()
        self._thread = threading.Thread(target=self._control_loop, name="skydrive-robot", daemon=True)
        self._thread.start()

    def _wait_until_settled(self, goal_q: np.ndarray, tol_deg: float = 4.5, timeout_s: float = 6.0) -> bool:
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline and not self._stop_event.is_set():
            with self._lock:
                if not self.connected or not self.torque_enabled or self._faulted:
                    return False
                err = float(np.max(np.abs(self.present_q[:5] - goal_q[:5])))
                cmd_err = float(np.max(np.abs(self.cmd_q[:5] - goal_q[:5])))
            if err <= tol_deg and cmd_err <= tol_deg:
                return True
            time.sleep(0.05)
        return False

    def _ramp_down_torque(self) -> None:
        """Monotonically step down Torque_Limit (never exceeding active per-joint cap) before disabling torque."""
        if self.cfg.mock or self._robot is None:
            return
        try:
            for level in (650, 400, 220, 120, 50):
                for motor in ARM_JOINTS:
                    cap = PIANO_TORQUE_LIMITS[motor] if self.piano_mode else 1000
                    if level <= cap:
                        self._robot.bus.write("Torque_Limit", motor, level)
                time.sleep(0.12)
        except Exception as exc:
            logger.debug("Torque ramp-down skipped: %s", exc)

    def _safe_retract_park_sync(self) -> None:
        """2-stage zero-swing-forward park: lift clear if low, pull back to q_mid, then fold behind base."""
        try:
            with self._lock:
                self._parking = True
                cur_q = self.present_q.copy()
                grip_tgt = float(self.target_q[5])
                cur_ee = self.kin.ee_state(cur_q[:5])

            # Stage 1: If already behind base (x < 0 and elbow < -20), fold directly to PARK_Q.
            # Otherwise lift & pull back through q_mid=[pan, -95, 30, 90, pan] (max X <= 185mm, min Z >= 9.6mm).
            if not (cur_ee["x"] < 0.0 and cur_q[2] < -20.0):
                if self.piano_mode:
                    plane_z = self.piano_cal.hover_plane_z(cur_ee["x"], cur_ee["y"])
                    safe_z = plane_z if plane_z is not None else 0.015
                    if cur_ee["z"] < safe_z - 0.005:
                        self._ensure_safe_lift_sync(safe_z)
                        with self._lock:
                            cur_q = self.present_q.copy()
                mid_q = np.array([cur_q[0], -85.0, 30.0, 90.0, cur_q[4], grip_tgt], dtype=np.float64)
                with self._lock:
                    self._interp_space = "joint"
                    self._slew_rate_deg_s = float(self.cfg.park_deg_per_sec)
                    self.target_q = mid_q
                    self.target_ee = self.kin.ee_state(mid_q[:5])
                    self._cmd_epoch += 1
                self._wake_event.set()
                if not self._wait_until_settled(mid_q, tol_deg=9.0, timeout_s=3.0):
                    return

            # Stage 2: Fold all the way behind base to PARK_Q (x=-192.5mm, z=+344.9mm)
            park_goal = PARK_Q.copy()
            park_goal[5] = grip_tgt
            with self._lock:
                self._interp_space = "joint"
                self._slew_rate_deg_s = float(self.cfg.park_deg_per_sec)
                self.target_q = park_goal
                self.target_ee = self.kin.ee_state(park_goal[:5])
                self._locked_z_m = float(self.target_ee["z"])
                self._cmd_epoch += 1
            self._wake_event.set()
            settled = self._wait_until_settled(park_goal, tol_deg=6.0, timeout_s=6.0)
            # Cool-park: once safely behind the base, relax arm torque so shoulder_lift never cooks
            # while resting between melodies (gripper stays energized in Piano Mode so finger stays clamped!)
            with self._lock:
                cur_ee2 = self.kin.ee_state(self.present_q[:5])
                if settled and cur_ee2["x"] < -0.08 and self.present_q[1] < -70.0 and not self._shutting_down:
                    self._pending_cool_park = True
            self._wake_event.set()
        finally:
            with self._lock:
                self._parking = False
                if self.status_msg == "PARKING":
                    self.status_msg = "PARKED"

    def park(self) -> None:
        """Command a 2-stage safe retracted-back park (lifts up first, then folds all the way back)."""
        self._piano_cancel.set()
        with self._lock:
            self._piano_queue.clear()
            self._piano_current_note = ""
            self._piano_last_error = ""
            self._freeze_trim = False
            if self._shutting_down or self._faulted:
                return
            if not self.connected or not self.torque_enabled:
                self.status_msg = "TORQUE OFF"
                return
            self.status_msg = "PARKING"
            self.last_action = "PARK"
            self.last_action_ts = time.time()
        threading.Thread(target=self._safe_retract_park_sync, name="skydrive-park", daemon=True).start()

    def disconnect(self) -> None:
        """Cancel all tasks, safely retract-park all the way back, ramp down torque, and disconnect."""
        with self._disconnect_lock:
            if not self.connected and self._robot is None and self._thread is None:
                return

            self._piano_cancel.set()
            pt = self._piano_thread
            if pt is not None and pt.is_alive() and pt is not threading.current_thread():
                pt.join(timeout=2.0)

            with self._lock:
                self._shutting_down = True
                should_park = (
                    self.cfg.park_on_exit
                    and self.connected
                    and self.torque_enabled
                    and not self._faulted
                    and self._thread is not None
                )
                should_ramp = (
                    self.connected
                    and self.torque_enabled
                    and not self._faulted
                )

            if should_park:
                logger.info("Gracefully retract-parking arm before shutdown...")
                with self._lock:
                    self._parking = True
                    self.status_msg = "PARKING"
                self._safe_retract_park_sync()
                time.sleep(0.15)

            self._stop_event.set()
            self._wake_event.set()
            if self._thread is not None:
                self._thread.join(timeout=2.5)
                self._thread = None

            if self._robot is not None:
                if should_park or should_ramp:
                    self._ramp_down_torque()
                try:
                    self._robot.disconnect()
                except Exception as exc:
                    logger.warning("Error disconnecting robot: %s", exc)
                self._robot = None

            with self._lock:
                self.connected = False
                self._parking = False
                self.status_msg = "OFFLINE"

    def _control_loop(self) -> None:
        dt_target = 1.0 / max(self.cfg.control_hz, 5.0)
        next_deadline = time.perf_counter()
        while not self._stop_event.is_set():
            t0 = time.perf_counter()
            dt = max(1e-3, min(t0 - self._last_loop_ts, 0.15))
            self._last_loop_ts = t0
            try:
                self._tick(dt)
                self._consec_errors = 0
            except Exception as exc:
                self._consec_errors += 1
                logger.exception("Robot control tick failed (%d): %s", self._consec_errors, exc)
                with self._lock:
                    self.status_msg = f"ERR: {exc}"
                    if self._consec_errors >= 5:
                        self._faulted = True
                        self.target_q = self.present_q.copy()
                        self.cmd_q = self.present_q.copy()
                        ee = self.kin.ee_state(self.present_q[:5])
                        self.cmd_ee = ee.copy()
                        self.target_ee = ee.copy()
                        self.status_msg = "COMM FAULT"
            elapsed = time.perf_counter() - t0
            with self._lock:
                self._last_tick_ms = elapsed * 1000.0
                self._actual_hz = 0.85 * self._actual_hz + 0.15 * (1.0 / max(dt, 1e-3))

            next_deadline += dt_target
            now = time.perf_counter()
            if next_deadline < now - dt_target:
                next_deadline = now
            sleep_s = next_deadline - now
            if sleep_s > 0:
                if self._wake_event.wait(timeout=sleep_s):
                    self._wake_event.clear()
                    next_deadline = time.perf_counter()
            else:
                self._wake_event.clear()

    def _advance_setpoint(
        self,
        cmd_q: np.ndarray,
        cmd_ee: dict[str, float],
        tgt_q: np.ndarray,
        tgt_ee: dict[str, float],
        interp_space: str,
        max_step: np.ndarray,
        dt: float,
        measured: np.ndarray | None,
    ) -> tuple[np.ndarray, dict[str, float], float, bool]:
        """Advance cmd_q smoothly along a straight Cartesian line (IK) or synchronized joint path.

        Returns (next_q, next_ee, next_ramp, branch_reconciled).
        """
        lag_scale = 1.0
        if measured is not None:
            lead_ratios = np.abs(cmd_q[:5] - measured[:5]) / MAX_LEAD_DEG[:5]
            max_lead_ratio = float(np.max(lead_ratios))
            if max_lead_ratio > 0.65:
                lag_scale = max(0.15, 1.0 - (max_lead_ratio - 0.65) / 0.35)

        if interp_space == "cartesian":
            dx = tgt_ee["x"] - cmd_ee["x"]
            dy = tgt_ee["y"] - cmd_ee["y"]
            dz = tgt_ee["z"] - cmd_ee["z"]
            dp = tgt_ee["pitch_deg"] - cmd_ee["pitch_deg"]
            dr = tgt_ee["roll_deg"] - cmd_ee["roll_deg"]
            dist_m = math.sqrt(dx * dx + dy * dy + dz * dz)

            if dist_m < 1e-4 and abs(dp) < 0.05 and abs(dr) < 0.05:
                # If Cartesian pose is reached but target_q is on a different joint branch (>3 deg),
                # reconcile target_q to cmd_q instead of pulling toward a conflicting elbow branch!
                if float(np.max(np.abs(tgt_q[:5] - cmd_q[:5]))) > 3.0:
                    next_q = cmd_q.copy()
                    next_q[5] += float(np.clip(tgt_q[5] - cmd_q[5], -max_step[5], max_step[5]))
                    return next_q, self.kin.ee_state(next_q[:5]), 0.0, True
                next_q = _sync_slew(cmd_q, tgt_q, max_step * lag_scale)
                return next_q, self.kin.ee_state(next_q[:5]), 0.0, False

            ramp = min(1.0, max(0.75, self._vel_ramp + dt / 0.04))
            eff_scale = ramp * lag_scale

            lin_step = max(self._lin_speed_m_s * dt * eff_scale, 1e-5)
            pitch_step = max(self.cfg.max_pitch_deg_per_sec * dt * eff_scale, 1e-3)
            roll_step = max(self.cfg.max_roll_deg_per_sec * dt * eff_scale, 1e-3)

            req_ratio = max(dist_m / lin_step, abs(dp) / pitch_step, abs(dr) / roll_step, 1.0)
            alpha = 1.0 / req_ratio

            next_xyz = np.array(
                [cmd_ee["x"] + alpha * dx, cmd_ee["y"] + alpha * dy, cmd_ee["z"] + alpha * dz],
                dtype=np.float64,
            )
            next_pitch = cmd_ee["pitch_deg"] + alpha * dp
            next_roll = cmd_ee["roll_deg"] + alpha * dr

            res = self.kin.solve_ik_detailed(
                cmd_q[:5],
                next_xyz,
                target_pitch_deg=next_pitch,
                target_roll_deg=next_roll,
                max_iters=18,
                accept_pos_m=0.004,
                accept_pitch_deg=3.0,
            )
            if res.converged and res.q_deg[2] >= ELBOW_MIN_CARTESIAN_DEG:
                cand_q = cmd_q.copy()
                cand_q[:5] = res.q_deg
                cand_q[5] = tgt_q[5]
                next_q = _sync_slew(cmd_q, cand_q, max_step * eff_scale)
                return next_q, self.kin.ee_state(next_q[:5]), ramp, False

            if self.piano_mode:
                # Never take a curved joint-space shortcut in Piano Mode if Cartesian IK fails
                return cmd_q.copy(), cmd_ee.copy(), 0.0, False

            next_q = _sync_slew(cmd_q, tgt_q, max_step * eff_scale)
            return next_q, self.kin.ee_state(next_q[:5]), ramp, False

        # Joint / HOME / PARK mode: synchronized proportional joint slew
        if float(np.max(np.abs(tgt_q[:5] - cmd_q[:5]))) < 0.05:
            next_q = _sync_slew(cmd_q, tgt_q, max_step * lag_scale)
            return next_q, self.kin.ee_state(next_q[:5]), 0.0, False
        ramp = min(1.0, max(0.70, self._vel_ramp + dt / 0.05))
        next_q = _sync_slew(cmd_q, tgt_q, max_step * ramp * lag_scale)
        return next_q, self.kin.ee_state(next_q[:5]), ramp, False

    def _tick(self, dt: float) -> None:
        with self._lock:
            if not self.connected:
                return
            pending_torque = self._pending_torque
            if self._faulted and pending_torque is None:
                return
            self._pending_torque = None
            pending_cool = self._pending_cool_park
            self._pending_cool_park = None
            epoch = self._cmd_epoch
            pending_p = self._pending_p_coeff
            self._pending_p_coeff = None
            torque = self.torque_enabled
            cool_parked = self._cool_parked
            piano_mode_now = self.piano_mode
            tgt = self.target_q.copy()
            tgt_ee = self.target_ee.copy()
            cmd_q = self.cmd_q.copy()
            cmd_ee = self.cmd_ee.copy()
            trim_q = self.trim_q.copy()
            interp_space = self._interp_space
            slew_rate = self._slew_rate_deg_s
            cur = self.present_q.copy()
            prev_meas = self._prev_measured_q.copy()

        # Apply queued torque transitions exclusively from the control thread (even after a fault!)
        if pending_torque is not None:
            torque = pending_torque
            if not self.cfg.mock and self._robot is not None:
                pos = self._robot.bus.sync_read("Present_Position", num_retry=2)
                measured_now = np.array([float(pos[j]) for j in ALL_JOINTS], dtype=np.float64)
                if torque:
                    self._restore_torque_limits(self._robot, piano_mode=piano_mode_now)
                    goal_now = measured_now.copy()
                    if piano_mode_now:
                        goal_now[5] = float(tgt[5])
                    self._robot.bus.sync_write(
                        "Goal_Position", {j: float(goal_now[i]) for i, j in enumerate(ALL_JOINTS)}
                    )
                    self._robot.bus.enable_torque()
                else:
                    self._ramp_down_torque()
                    if piano_mode_now:
                        self._robot.bus.disable_torque(list(ARM_JOINTS))
                    else:
                        self._robot.bus.disable_torque()
                cur = measured_now
            cmd_q = cur.copy()
            new_tgt = cur.copy()
            if piano_mode_now:
                cmd_q[5] = float(tgt[5])
                new_tgt[5] = float(tgt[5])
            trim_q = np.zeros(6, dtype=np.float64)
            ee = self.kin.ee_state(cur[:5])
            with self._lock:
                self.torque_enabled = torque
                self._cool_parked = False
                self.present_q = cur.copy()
                self._prev_measured_q = cur.copy()
                self._meas_vel_deg_s = np.zeros(6, dtype=np.float64)
                self._smooth_vel_deg_s = np.zeros(6, dtype=np.float64)
                self.target_q = new_tgt.copy()
                self.cmd_q = cmd_q.copy()
                self.trim_q = trim_q.copy()
                self._last_written_goal_q = None
                self.cmd_ee = ee.copy()
                self.target_ee = ee.copy()
                self._locked_z_m = float(ee["z"])
                self._vel_ramp = 0.0
                self.status_msg = ("PIANO MODE" if piano_mode_now else "LIVE") if torque else "TORQUE OFF"
            return

        # Apply cool-park / wake-from-cool-park exclusively on the control thread
        if pending_cool is not None and not self.cfg.mock and self._robot is not None and torque:
            try:
                pos = self._robot.bus.sync_read("Present_Position", num_retry=2)
                measured_now = np.array([float(pos[j]) for j in ALL_JOINTS], dtype=np.float64)
                if pending_cool:
                    self._ramp_down_torque()
                    self._robot.bus.disable_torque(list(ARM_JOINTS))
                    cool_parked = True
                else:
                    self._restore_torque_limits(self._robot, piano_mode=piano_mode_now)
                    goal_now = measured_now.copy()
                    if piano_mode_now:
                        goal_now[5] = float(tgt[5])
                    self._robot.bus.sync_write(
                        "Goal_Position", {j: float(goal_now[i]) for i, j in enumerate(ALL_JOINTS)}
                    )
                    self._robot.bus.enable_torque(list(ARM_JOINTS))
                    cool_parked = False
                cur = measured_now
                cmd_q = cur.copy()
                new_tgt = cur.copy()
                if piano_mode_now:
                    cmd_q[5] = float(tgt[5])
                    new_tgt[5] = float(tgt[5])
                ee = self.kin.ee_state(cur[:5])
                with self._lock:
                    self._cool_parked = cool_parked
                    self.present_q = cur.copy()
                    self._prev_measured_q = cur.copy()
                    self.target_q = new_tgt.copy()
                    self.cmd_q = cmd_q.copy()
                    self.trim_q = np.zeros(6, dtype=np.float64)
                    self._last_written_goal_q = None
                    self.cmd_ee = ee.copy()
                    self.target_ee = ee.copy()
                    self._locked_z_m = float(ee["z"])
                    self._vel_ramp = 0.0
                    self.status_msg = "PARKED (COOL)" if cool_parked else ("PIANO MODE" if piano_mode_now else "LIVE")
                return
            except Exception as exc:
                logger.warning("Cool-park transition failed: %s", exc)
        elif pending_cool is not None and self.cfg.mock:
            with self._lock:
                self._cool_parked = bool(pending_cool)
                if pending_cool:
                    self.status_msg = "PARKED (COOL)"
            cool_parked = bool(pending_cool)

        if pending_p is not None and not self.cfg.mock and self._robot is not None and not cool_parked:
            try:
                for motor in ARM_JOINTS:
                    limit = PIANO_TORQUE_LIMITS[motor] if piano_mode_now else 1000
                    self._robot.bus.write("Torque_Limit", motor, limit)
                for motor in ("shoulder_lift", "elbow_flex", "wrist_flex"):
                    self._robot.bus.write("P_Coefficient", motor, int(pending_p))
            except Exception as exc:
                logger.warning("Could not set P_Coefficient=%s / Torque_Limit: %s", pending_p, exc)

        max_step = np.array([slew_rate * dt] * 5 + [max(160.0, slew_rate * 2.5) * dt], dtype=np.float64)

        if self.cfg.mock:
            if torque:
                cmd_q, cmd_ee, next_ramp, reconciled = self._advance_setpoint(
                    cmd_q, cmd_ee, tgt, tgt_ee, interp_space, max_step, dt, None
                )
                new_q = cmd_q.copy()
                with self._lock:
                    if self._cmd_epoch != epoch:
                        return
                    self.cmd_q = cmd_q
                    self.cmd_ee = cmd_ee
                    if reconciled:
                        self.target_q[:5] = cmd_q[:5].copy()
                    self._vel_ramp = next_ramp
                    self._prev_measured_q = self.present_q.copy()
                    signed_v = (new_q - self.present_q) / max(dt, 1e-3)
                    self._meas_vel_deg_s = np.abs(signed_v)
                    alpha_v = min(1.0, dt / 0.08)
                    self._smooth_vel_deg_s = (1.0 - alpha_v) * self._smooth_vel_deg_s + alpha_v * signed_v
                    self.present_q = new_q
                    if self.status_msg in ("HOMING", "PARKING") and np.max(np.abs(tgt[:5] - new_q[:5])) < 1.0:
                        self.status_msg = "SIM READY"
            return

        # Single hardware sync_read per tick
        pos = self._robot.bus.sync_read("Present_Position", num_retry=2)
        measured = np.array([float(pos[j]) for j in ALL_JOINTS], dtype=np.float64)
        signed_vel = (measured - prev_meas) / max(dt, 1e-3)
        meas_vel = np.abs(signed_vel)
        alpha_v = min(1.0, dt / 0.08)

        # Low-rate (0.5 Hz) thermal & hardware-status check — <1ms every 160 ticks, zero latency impact
        now_diag = time.monotonic()
        if now_diag - self._last_diag_ts >= 2.0:
            self._last_diag_ts = now_diag
            try:
                temps_raw = self._robot.bus.sync_read("Present_Temperature", list(ARM_JOINTS), num_retry=1)
                status_raw = self._robot.bus.sync_read("Status", list(ARM_JOINTS), num_retry=1)
                temps = {m: int(temps_raw[m]) for m in ARM_JOINTS if m in temps_raw}
                hws = {m: int(status_raw[m]) for m in ARM_JOINTS if m in status_raw}
                max_t = max(temps.values()) if temps else 0
                overheat_motor = next(
                    (m for m in ARM_JOINTS if (hws.get(m, 0) & 0x04) or temps.get(m, 0) >= 70),
                    None,
                )
                with self._lock:
                    self._servo_temps = temps
                    self._servo_hw_status = hws
                    self._max_temp_c = max_t
                    if overheat_motor is not None:
                        self._piano_cancel.set()
                        self._piano_queue.clear()
                        msg = f"OVERHEAT: {overheat_motor} {temps.get(overheat_motor, 0)}C"
                        self.status_msg = msg
                        self._piano_last_error = msg
            except Exception:
                pass

        if torque and not cool_parked:
            cmd_q, cmd_ee, next_ramp, reconciled = self._advance_setpoint(
                cmd_q, cmd_ee, tgt, tgt_ee, interp_space, max_step, dt, measured
            )
            # Hard per-joint lead safety clamp, then immediately resync cmd_ee so cache matches cmd_q
            clipped_q = np.clip(cmd_q, measured - MAX_LEAD_DEG, measured + MAX_LEAD_DEG)
            if not np.allclose(clipped_q[:5], cmd_q[:5]):
                cmd_q = clipped_q
                cmd_ee = self.kin.ee_state(cmd_q[:5])

            # Physical contact guard: if arm is stationary and target Z is >12mm below measured Z,
            # do not wind up downward trim into the table.
            meas_ee = self.kin.ee_state(measured[:5])
            pressing_down = (
                float(np.max(meas_vel[:5])) < 6.0
                and (meas_ee["z"] - tgt_ee["z"]) > 0.012
            )

            # Hold integral gravity trim frozen during motion; integrate only outside
            # deadband when settled & low velocity so stiction never causes hunting/jitter.
            # In Piano Mode, use a tighter 0.35 deg deadband, faster gain, and a small
            # bounded shoulder_pan trim (±2.2 deg) to close STS3215 base stiction (<1.5mm XY).
            deadband = 0.30 if self.piano_mode else TRIM_DEADBAND_DEG
            err_from_cmd = cmd_q - measured
            deadband_err = np.sign(err_from_cmd) * np.maximum(np.abs(err_from_cmd) - deadband, 0.0)
            vel_thresh = 20.0 if self.piano_mode else 12.0
            at_target = (np.abs(tgt - cmd_q) < 1.5) & (meas_vel < vel_thresh)
            # A stationary elbow during a moving wrist is tracking lag, not
            # gravity error. Learn piano trim only once the whole arm settles.
            if self.piano_mode and not np.all(at_target[:5]):
                at_target[:] = False
            gain = 2.20 if self.piano_mode else 0.45
            max_trim = (
                np.array([2.2, 6.0, 5.0, 3.0, 0.0, 0.0], dtype=np.float64)
                if self.piano_mode
                else MAX_TRIM_DEG
            )
            trim_rate = np.zeros(6, dtype=np.float64) if self._freeze_trim else np.where(at_target, gain * deadband_err * dt, 0.0)
            prev_trim = trim_q
            trim_q = np.clip(trim_q + trim_rate, -max_trim, max_trim)
            if pressing_down:
                # Never wind positive (downward) trim into a surface, but always allow
                # stale negative (upward) gravity trim to unwind back to zero!
                trim_q[1:4] = np.minimum(trim_q[1:4], np.maximum(prev_trim[1:4], 0.0))

            goal = cmd_q + trim_q
            goal = np.clip(goal, measured - MAX_LEAD_DEG, measured + MAX_LEAD_DEG)
            goal[:5] = self.kin.clamp_joints(goal[:5])
            goal[5] = float(np.clip(goal[5], 0.0, 100.0))

            # If STOP or another command superseded this tick while reading serial, skip stale write
            with self._lock:
                if self._cmd_epoch != epoch:
                    self._prev_measured_q = self.present_q.copy()
                    self._meas_vel_deg_s = meas_vel
                    self._smooth_vel_deg_s = (1.0 - alpha_v) * self._smooth_vel_deg_s + alpha_v * signed_vel
                    self.present_q = measured
                    return
                last_written = self._last_written_goal_q

            settled_all = bool(np.all(np.abs(tgt - cmd_q) < 0.25))
            should_write = (
                not settled_all
                or last_written is None
                or float(np.max(np.abs(goal - last_written))) >= GOAL_WRITE_DEADBAND_DEG
            )
            if should_write:
                self._robot.bus.sync_write(
                    "Goal_Position", {j: float(goal[i]) for i, j in enumerate(ALL_JOINTS)}
                )
            with self._lock:
                if self._cmd_epoch != epoch:
                    self._prev_measured_q = self.present_q.copy()
                    self._meas_vel_deg_s = meas_vel
                    self._smooth_vel_deg_s = (1.0 - alpha_v) * self._smooth_vel_deg_s + alpha_v * signed_vel
                    self.present_q = measured
                    return
                if should_write:
                    self._last_written_goal_q = goal.copy()
                self._prev_measured_q = self.present_q.copy()
                self._meas_vel_deg_s = meas_vel
                self._smooth_vel_deg_s = (1.0 - alpha_v) * self._smooth_vel_deg_s + alpha_v * signed_vel
                self.present_q = measured
                self.cmd_q = cmd_q
                self.cmd_ee = cmd_ee
                if reconciled:
                    self.target_q[:5] = cmd_q[:5].copy()
                self.trim_q = trim_q
                self._vel_ramp = next_ramp
                if self.status_msg in ("HOMING", "PARKING") and np.max(np.abs(tgt[:5] - measured[:5])) < 2.5:
                    self.status_msg = "LIVE"
        else:
            ee = self.kin.ee_state(measured[:5])
            with self._lock:
                self._prev_measured_q = self.present_q.copy()
                self._meas_vel_deg_s = meas_vel
                self._smooth_vel_deg_s = (1.0 - alpha_v) * self._smooth_vel_deg_s + alpha_v * signed_vel
                self.present_q = measured
                self.target_q = measured.copy()
                self.cmd_q = measured.copy()
                self.trim_q = np.zeros(6, dtype=np.float64)
                self.cmd_ee = ee.copy()
                self.target_ee = ee.copy()
                self._vel_ramp = 0.0

    def _rotate_xy(self, dx: float, dy: float) -> tuple[float, float]:
        rad = math.radians(self.xy_yaw_deg)
        c, s = math.cos(rad), math.sin(rad)
        return dx * c - dy * s, dx * s + dy * c

    def _is_lagging_worse_unlocked(self, cand_q: np.ndarray) -> str | None:
        """Only flag LAGGING when a joint is genuinely stalled (high cmd-vs-measured error & near-zero velocity)."""
        cmd_lag = np.abs(self.cmd_q[:5] - self.present_q[:5])
        ratios = cmd_lag / MAX_LEAD_DEG[:5]
        worst = int(np.argmax(ratios))
        if ratios[worst] < 0.85 or float(self._meas_vel_deg_s[worst]) > 8.0:
            return None
        new_err = abs(float(cand_q[worst] - self.present_q[worst]))
        cur_err = abs(float(self.target_q[worst] - self.present_q[worst]))
        if new_err > cur_err + 0.5:
            return ARM_JOINTS[worst]
        return None

    def _valid_ik_candidate(self, res, ref_q: np.ndarray, max_jump_deg: float = 20.0) -> bool:
        if not res.converged:
            return False
        if res.q_deg[2] < ELBOW_MIN_CARTESIAN_DEG:
            return False
        return float(np.max(np.abs(res.q_deg[:4] - ref_q[:4]))) <= max_jump_deg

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
            if self._shutting_down:
                return
            if not self.connected or not self.torque_enabled:
                self.status_msg = "TORQUE OFF"
                return
            if self._faulted:
                self.status_msg = "COMM FAULT"
                return
            if self._piano_playing:
                return

            preset = STEP_PRESETS[self.step_level]
            dx = float(np.clip(dx, -1.0, 1.0))
            dy = float(np.clip(dy, -1.0, 1.0))
            dz = float(np.clip(dz, -1.0, 1.0))
            dpitch = float(np.clip(dpitch, -1.0, 1.0))
            droll = float(np.clip(droll, -1.0, 1.0))
            dgrip = float(np.clip(dgrip, -1.0, 1.0))

            # Lock gripper in Piano Mode so the v2 piano finger can never be accidentally dropped
            if self.piano_mode:
                if dgrip != 0.0 and not any(v != 0.0 for v in (dx, dy, dz, dpitch, droll)):
                    self.status_msg = "GRIP LOCKED (PIANO)"
                    return
                dgrip = 0.0
            else:
                self.target_q[5] = float(np.clip(self.target_q[5] + dgrip * preset["grip"], 0.0, 100.0))

            if any(v != 0.0 for v in (dx, dy, dz, dpitch, droll)):
                if self._interp_space != "cartesian":
                    self.cmd_ee = self.kin.ee_state(self.cmd_q[:5])

                cur_ee = self.target_ee.copy()
                cmd_ee = self.cmd_ee
                meas_ee = self.kin.ee_state(self.present_q[:5])

                # Piano Mode low-Z clearance interlock: while below calibrated hover plane,
                # ONLY allow vertical lift (dz > 0) — never drag sideways through keys!
                if self.piano_mode and self.piano_cal.is_calibrated:
                    plane_z = self.piano_cal.hover_plane_z(meas_ee["x"], meas_ee["y"])
                    if plane_z is not None and meas_ee["z"] < plane_z - 0.003:
                        if any(v != 0.0 for v in (dx, dy, dpitch, droll)) or dz < 0.0:
                            self.status_msg = "LIFT FIRST (R)"
                            return

                rx, ry = self._rotate_xy(dx * preset["xyz_m"], dy * preset["xyz_m"])
                rz = dz * preset["xyz_m"]

                # Physical contact guard: only trigger when the actual servo goal (cmd_q + trim_q)
                # is genuinely pushing downward (>10mm below measured Z) AND the arm has stopped moving.
                goal_q = np.clip(
                    self.cmd_q + self.trim_q,
                    self.present_q - MAX_LEAD_DEG,
                    self.present_q + MAX_LEAD_DEG,
                )
                push_m = meas_ee["z"] - self.kin.ee_state(goal_q[:5])["z"]
                if (
                    rz < 0.0
                    and not self.cfg.mock
                    and push_m > 0.010
                    and float(np.max(self._meas_vel_deg_s[:5])) < 6.0
                    and (meas_ee["z"] - cur_ee["z"]) > 0.015
                ):
                    self.status_msg = "CONTACT"
                    return

                # Fixed direction reversal: check opposite sign AND >2mm backlog (not meters*meters!)
                if rx != 0.0 and (cur_ee["x"] - cmd_ee["x"]) * rx < 0.0 and abs(cur_ee["x"] - cmd_ee["x"]) > 0.002:
                    cur_ee["x"] = cmd_ee["x"]
                if ry != 0.0 and (cur_ee["y"] - cmd_ee["y"]) * ry < 0.0 and abs(cur_ee["y"] - cmd_ee["y"]) > 0.002:
                    cur_ee["y"] = cmd_ee["y"]
                if rz != 0.0 and (cur_ee["z"] - cmd_ee["z"]) * rz < 0.0 and abs(cur_ee["z"] - cmd_ee["z"]) > 0.002:
                    cur_ee["z"] = cmd_ee["z"]

                # Bound held-key target backlog to at most 30mm ahead of cmd_ee
                cand_x = cur_ee["x"] + rx
                cand_y = cur_ee["y"] + ry
                # Keep Z locked to _locked_z_m during pure XY (W/A/S/D) moves so height NEVER drifts!
                if rz == 0.0 and dpitch == 0.0 and droll == 0.0:
                    cand_z = self._locked_z_m
                else:
                    cand_z = cur_ee["z"] + rz
                lead_vec = np.array(
                    [cand_x - cmd_ee["x"], cand_y - cmd_ee["y"], cand_z - cmd_ee["z"]], dtype=np.float64
                )
                lead_dist = float(np.linalg.norm(lead_vec))
                max_backlog_m = max(0.030, preset["xyz_m"])
                if lead_dist > max_backlog_m:
                    lead_vec *= max_backlog_m / lead_dist
                    cand_x = cmd_ee["x"] + float(lead_vec[0])
                    cand_y = cmd_ee["y"] + float(lead_vec[1])
                    if rz != 0.0:
                        cand_z = cmd_ee["z"] + float(lead_vec[2])

                cur_x, cur_y, cur_z = cur_ee["x"], cur_ee["y"], cur_ee["z"]
                cur_r = math.hypot(cur_x, cur_y)
                tx, ty, tz = cand_x, cand_y, cand_z
                clamped_floor = False

                # Single unified optional Z floor check (None = OFF by default)
                if self.z_min_m is not None and tz < self.z_min_m:
                    if cur_z <= self.z_min_m + 1e-4 and rz < 0.0:
                        self.status_msg = f"Z FLOOR {int(round(self.z_min_m * 1000))}mm"
                        return
                    if cur_z >= self.z_min_m:
                        tz = self.z_min_m
                        clamped_floor = True
                    elif rz < 0.0:
                        self.status_msg = f"Z FLOOR {int(round(self.z_min_m * 1000))}mm"
                        return

                # Only keep a tiny center-column singularity guard (r_min_m = 25mm); NO outer r_max_m wall!
                new_r = math.hypot(tx, ty)
                if new_r < self.cfg.r_min_m and new_r > 1e-6:
                    r_floor = min(self.cfg.r_min_m, cur_r) if cur_r < self.cfg.r_min_m else self.cfg.r_min_m
                    if new_r < r_floor:
                        scale = r_floor / new_r
                        tx *= scale
                        ty *= scale

                cur_pitch = cur_ee["pitch_deg"]
                if dpitch != 0.0:
                    req_dpitch = dpitch * preset["pitch_deg"]
                    tpitch = float(np.clip(cur_pitch + req_dpitch, -125.0, 60.0))
                else:
                    req_dpitch = 0.0
                    tpitch = cur_pitch

                troll = float(
                    np.clip(
                        cur_ee["roll_deg"] + droll * preset["roll_deg"],
                        self.kin.lower_deg[4],
                        self.kin.upper_deg[4],
                    )
                )

                base_xyz = np.array([cur_x, cur_y, cur_z], dtype=np.float64)
                delta_xyz = np.array([tx - cur_x, ty - cur_y, tz - cur_z], dtype=np.float64)
                step_dist = float(np.linalg.norm(delta_xyz))
                is_pure_xyz = (dpitch == 0.0 and droll == 0.0 and step_dist > 1e-5)

                chosen = None
                status = "OK"
                last_res = None

                if dpitch != 0.0 and step_dist < 1e-5:
                    # Pitch step with progressive fallback (100% -> 50% -> 25%) near wrist limits
                    for frac in (1.0, 0.5, 0.25):
                        cand_pitch = float(np.clip(cur_pitch + frac * req_dpitch, -125.0, 60.0))
                        if abs(cand_pitch - cur_pitch) < 0.2:
                            continue
                        res = self.kin.solve_ik_detailed(
                            self.target_q[:5],
                            base_xyz,
                            target_pitch_deg=cand_pitch,
                            target_roll_deg=troll,
                            accept_pos_m=0.003,
                            accept_pitch_deg=1.5,
                        )
                        last_res = res
                        if self._valid_ik_candidate(res, self.target_q[:5], max_jump_deg=20.0):
                            chosen = res
                            status = "PARTIAL PITCH" if frac < 1.0 else "OK"
                            break
                elif is_pure_xyz:
                    # 1) Full step with strict pitch (tight 20 deg joint jump cap prevents sudden jumps)
                    res = self.kin.solve_ik_detailed(
                        self.target_q[:5],
                        base_xyz + delta_xyz,
                        target_pitch_deg=tpitch,
                        target_roll_deg=troll,
                        accept_pos_m=0.003,
                        accept_pitch_deg=2.0,
                    )
                    last_res = res
                    if self._valid_ik_candidate(res, self.target_q[:5], max_jump_deg=20.0):
                        chosen = res
                        if clamped_floor:
                            status = f"Z FLOOR {int(round(self.z_min_m * 1000))}mm" if self.z_min_m is not None else "OK"

                    # 2) If full step failed due to large joint jump near folded limit, subdivide BEFORE relaxing pitch
                    if chosen is None and last_res is not None and last_res.converged:
                        for frac in (0.5, 0.25):
                            res = self.kin.solve_ik_detailed(
                                self.target_q[:5],
                                base_xyz + frac * delta_xyz,
                                target_pitch_deg=tpitch,
                                target_roll_deg=troll,
                                accept_pos_m=0.003,
                                accept_pitch_deg=2.0,
                            )
                            last_res = res
                            if self._valid_ik_candidate(res, self.target_q[:5], max_jump_deg=20.0):
                                chosen = res
                                status = "PARTIAL STEP"
                                break

                    # 3) Smooth pitch relaxation for reaching far forward, high up, or close in
                    if chosen is None:
                        for pw, max_p_err in ((0.015, 25.0), (0.0, 180.0)):
                            for frac in (1.0, 0.5):
                                cand_xyz = base_xyz + frac * delta_xyz
                                res = self.kin.solve_ik_detailed(
                                    self.target_q[:5],
                                    cand_xyz,
                                    target_pitch_deg=tpitch if pw > 0.0 else None,
                                    target_roll_deg=troll,
                                    pitch_weight=pw if pw > 0.0 else 0.08,
                                    accept_pos_m=0.003,
                                    accept_pitch_deg=max_p_err,
                                )
                                last_res = res
                                if self._valid_ik_candidate(res, self.target_q[:5], max_jump_deg=22.0):
                                    new_pos = self.kin.ee_state(res.q_deg)
                                    prog = float(
                                        np.dot(
                                            np.array(
                                                [new_pos["x"] - cur_x, new_pos["y"] - cur_y, new_pos["z"] - cur_z]
                                            ),
                                            delta_xyz / step_dist,
                                        )
                                    )
                                    if prog > 0.25 * frac * step_dist:
                                        chosen = res
                                        status = "PITCH RELAXED"
                                        break
                            if chosen is not None:
                                break

                    # 4) Tangential constant-radius edge slide so A/D always work at max reach
                    if chosen is None and (rx != 0.0 or ry != 0.0):
                        cand_r = math.hypot(tx, ty)
                        if cand_r > cur_r + 1e-5 and cur_r > 1e-5:
                            scale = cur_r / cand_r
                            arc_xyz = np.array([tx * scale, ty * scale, tz], dtype=np.float64)
                            if float(np.linalg.norm(arc_xyz - base_xyz)) > 1e-4:
                                res = self.kin.solve_ik_detailed(
                                    self.target_q[:5],
                                    arc_xyz,
                                    target_pitch_deg=tpitch,
                                    target_roll_deg=troll,
                                    accept_pos_m=0.003,
                                    accept_pitch_deg=3.0,
                                )
                                last_res = res
                                if self._valid_ik_candidate(res, self.target_q[:5], max_jump_deg=22.0):
                                    chosen = res
                                    status = "EDGE SLIDE"
                else:
                    # Pure roll or combined move
                    res = self.kin.solve_ik_detailed(
                        self.target_q[:5],
                        base_xyz + delta_xyz,
                        target_pitch_deg=tpitch,
                        target_roll_deg=troll,
                        accept_pos_m=0.003,
                        accept_pitch_deg=2.0,
                    )
                    last_res = res
                    if res.converged:
                        chosen = res
                        if droll != 0.0 and abs(troll - cur_ee["roll_deg"]) < 0.2:
                            status = "LIMIT: wrist_roll"

                if chosen is not None:
                    if self.piano_mode and droll == 0.0:
                        sq_roll = float(
                            np.clip(
                                chosen.q_deg[0] + PIANO_WRIST_ROLL_OFFSET_DEG,
                                self.kin.lower_deg[4],
                                self.kin.upper_deg[4],
                            )
                        )
                        chosen_q = chosen.q_deg.copy()
                        chosen_q[4] = sq_roll
                    else:
                        chosen_q = chosen.q_deg
                    lag_joint = None if self.cfg.mock else self._is_lagging_worse_unlocked(chosen_q)
                    if lag_joint is not None:
                        self.status_msg = f"LAGGING: {lag_joint}"
                    else:
                        self._interp_space = "cartesian"
                        self.target_q[:5] = chosen_q
                        self.target_ee = self.kin.ee_state(chosen_q)
                        if rz != 0.0 or dpitch != 0.0:
                            self._locked_z_m = float(self.target_ee["z"])
                        self._cmd_epoch += 1
                        self.status_msg = status
                else:
                    sat = last_res.saturated_joints if last_res is not None else ()
                    if dpitch != 0.0 and "wrist_flex" in sat:
                        self.status_msg = "PITCH LIMIT: move back (S)"
                    elif "wrist_flex" in sat and dx < 0:
                        self.status_msg = "BACK LIMIT: lower Z (F)"
                    elif sat:
                        self.status_msg = f"LIMIT: {sat[0]}"
                    else:
                        self.status_msg = "REACH LIMIT"
            else:
                self.status_msg = "OK"

            if label:
                self.last_action = label
                self.last_action_ts = time.time()
        self._wake_event.set()

    def set_gripper(self, value: float, label: str = "") -> None:
        with self._lock:
            if self._shutting_down or self._faulted:
                return
            if not self.connected or not self.torque_enabled:
                self.status_msg = "TORQUE OFF"
                return
            if self.piano_mode:
                self.status_msg = "GRIP LOCKED (PIANO)"
                return
            self.target_q[5] = float(np.clip(value, 0.0, 100.0))
            self._cmd_epoch += 1
            self.status_msg = "OK"
            if label:
                self.last_action = label
                self.last_action_ts = time.time()
        self._wake_event.set()

    def stop_motion(self) -> None:
        self._piano_cancel.set()
        with self._lock:
            self._piano_queue.clear()
            self._piano_current_note = ""
            if self._shutting_down:
                return
            self._slew_rate_deg_s = float(self.cfg.max_deg_per_sec)
            self._lin_speed_m_s = float(self.cfg.max_lin_m_per_sec)
            self._pending_p_coeff = 24 if self.piano_mode else 16
            # Snap arm to fresh measured pose (zero forward lead!) while preserving gripper squeeze
            hold_q = self.present_q.copy()
            hold_q[5] = float(self.target_q[5])
            ee = self.kin.ee_state(hold_q[:5])
            self.target_q = hold_q.copy()
            self.cmd_q = hold_q.copy()
            self.trim_q = np.zeros(6, dtype=np.float64)
            self.cmd_ee = ee.copy()
            self.target_ee = ee.copy()
            if not self.piano_mode:
                self._locked_z_m = float(ee["z"])
            self._vel_ramp = 0.0
            self._smooth_vel_deg_s = np.zeros(6, dtype=np.float64)
            self._last_written_goal_q = None
            self._cmd_epoch += 1
            self.status_msg = "STOPPED"
            self.last_action = "STOP"
            self.last_action_ts = time.time()
        self._wake_event.set()

    def release_hold(self) -> None:
        """Smoothly stop right at current cmd_q when a held key is released (zero coasting)."""
        with self._lock:
            if not self.connected or not self.torque_enabled or self._shutting_down or self._piano_playing:
                return
            ee = self.kin.ee_state(self.cmd_q[:5])
            self.target_q = self.cmd_q.copy()
            self.cmd_ee = ee.copy()
            self.target_ee = ee.copy()
            self._vel_ramp = 0.0
            self._smooth_vel_deg_s = np.zeros(6, dtype=np.float64)
            self._last_written_goal_q = None
            self._cmd_epoch += 1
        self._wake_event.set()

    def set_torque(self, enabled: bool) -> None:
        self._piano_cancel.set()
        with self._lock:
            self._piano_queue.clear()
            self._piano_current_note = ""
            if not self.connected or self._shutting_down:
                return
            self._pending_torque = bool(enabled)
            self._cmd_epoch += 1
            self.status_msg = "ENABLING..." if enabled else "DISABLING..."
        self._wake_event.set()

    def set_step_level(self, level: str) -> None:
        if level not in STEP_PRESETS:
            return
        with self._lock:
            self.step_level = level

    def set_xy_yaw(self, yaw_deg: float) -> None:
        with self._lock:
            self.xy_yaw_deg = float(yaw_deg) % 360.0

    def set_z_floor(self, z_min_m: float | None) -> float | None:
        with self._lock:
            if z_min_m is None:
                self.z_min_m = None
                self.status_msg = "FLOOR OFF"
            else:
                self.z_min_m = float(np.clip(z_min_m, -0.15, 0.25))
                self.status_msg = f"FLOOR {int(round(self.z_min_m * 1000))}mm"
            return self.z_min_m

    def set_z_floor_here(self) -> float:
        with self._lock:
            cur_z = self.kin.ee_state(self.present_q[:5])["z"]
            self.z_min_m = round(float(cur_z), 4)
            self.status_msg = f"FLOOR {int(round(self.z_min_m * 1000))}mm"
            return self.z_min_m

    def set_piano_mode(self, enabled: bool) -> bool:
        """Toggle Piano Mode (v2 finger tool offset + key-square wrist_roll + stiffer Z-hold + 450 torque cap)."""
        with self._lock:
            if self._piano_playing:
                self.status_msg = "WAIT FOR PLAYBACK"
                return self.piano_mode
            self.piano_mode = bool(enabled)
            offset = PIANO_V2_TOOL_OFFSET_M if self.piano_mode else (0.0, 0.0, 0.0)
            self.kin.set_tool_offset(offset)
            self.cmd_ee = self.kin.ee_state(self.cmd_q[:5])
            self.target_ee = self.kin.ee_state(self.target_q[:5])
            self._locked_z_m = float(self.target_ee["z"])
            self._pending_p_coeff = 24 if self.piano_mode else 16
            self._cmd_epoch += 1
            self.status_msg = "PIANO MODE" if self.piano_mode else "LIVE"
            return self.piano_mode

    def set_piano_calibration_point(self, key: str) -> dict[str, Any]:
        """Record the current finger-tip 3D hover pose as C4 or C5 calibration reference."""
        with self._lock:
            if self._piano_playing:
                self.status_msg = "WAIT FOR PLAYBACK"
                return self.piano_cal.to_dict()
            if not self.piano_mode:
                self.piano_mode = True
                self.kin.set_tool_offset(PIANO_V2_TOOL_OFFSET_M)
                self._pending_p_coeff = 24
                self._cmd_epoch += 1
            ee = self.kin.ee_state(self.present_q[:5])
            self.cmd_ee = self.kin.ee_state(self.cmd_q[:5])
            self.target_ee = self.kin.ee_state(self.target_q[:5])
            self._locked_z_m = float(ee["z"])
            xyz = np.array([ee["x"], ee["y"], ee["z"]], dtype=np.float64)
            k = key.strip().upper()
            if k == "C4":
                self.piano_cal.c4_xyz = xyz
                self.status_msg = "SET C4"
            elif k == "C5":
                self.piano_cal.c5_xyz = xyz
                self.status_msg = "SET C5"
            elif k == "CLEAR":
                self.piano_cal.c4_xyz = None
                self.piano_cal.c5_xyz = None
                self.status_msg = "CAL CLEARED"
            return self.piano_cal.to_dict()

    def set_strike_depth_mm(self, depth_mm: float, key_type: str = "white") -> float:
        with self._lock:
            if key_type == "black":
                self.piano_cal.black_depth_m = float(np.clip(depth_mm / 1000.0, 0.008, 0.040))
                return round(self.piano_cal.black_depth_m * 1000.0, 1)
            self.piano_cal.white_depth_m = float(np.clip(depth_mm / 1000.0, 0.010, 0.050))
            return round(self.piano_cal.white_depth_m * 1000.0, 1)

    def _solve_piano_pose(self, target_xyz: np.ndarray, ref_q5: np.ndarray, pitch_deg: float) -> np.ndarray | None:
        """Solve vertical finger-tip IK with automatic key-square wrist_roll and zero horizontal glide."""
        # If ref_q5 is parked/folded-back (elbow < -20 or wrist < 0), seed from standard upright piano pose
        seed_q5 = (
            np.array([0.0, -35.0, 35.0, 85.0, 0.0], dtype=np.float64)
            if (ref_q5[2] < -20.0 or ref_q5[3] < 0.0)
            else ref_q5
        )
        res = self.kin.solve_ik_detailed(
            seed_q5,
            target_xyz,
            target_pitch_deg=pitch_deg,
            target_roll_deg=None,
            accept_pos_m=0.003,
            accept_pitch_deg=3.5,
        )
        if not (res.converged and res.q_deg[2] >= ELBOW_MIN_CARTESIAN_DEG):
            res = self.kin.solve_ik_detailed(
                seed_q5,
                target_xyz,
                target_pitch_deg=pitch_deg,
                target_roll_deg=None,
                pitch_weight=0.04,
                accept_pos_m=0.003,
                accept_pitch_deg=7.5,
            )
        if not (res.converged and res.q_deg[2] >= ELBOW_MIN_CARTESIAN_DEG):
            return None
        q5 = res.q_deg.copy()
        q5[4] = float(
            np.clip(
                q5[0] + PIANO_WRIST_ROLL_OFFSET_DEG,
                self.kin.lower_deg[4],
                self.kin.upper_deg[4],
            )
        )
        return q5

    def _wake_from_cool_park_sync(self) -> bool:
        """Re-energize arm joints cleanly if resting in cool-park before unfolding."""
        with self._lock:
            if not self._cool_parked:
                return True
            if self._max_temp_c >= 70:
                self.status_msg = f"OVERHEAT: {self._max_temp_c}C (COOLING)"
                self._piano_last_error = self.status_msg
                return False
            self._pending_cool_park = False
        self._wake_event.set()
        deadline = time.monotonic() + 1.0
        while time.monotonic() < deadline and not self._piano_cancel.is_set():
            with self._lock:
                if not self._cool_parked:
                    return True
            time.sleep(0.015)
        with self._lock:
            return not self._cool_parked

    def _ensure_unfolded_sync(self, target_q5: np.ndarray) -> bool:
        """If arm is parked/folded-back behind base, safely unfold through q_mid to target_q5 (max X <= 185mm)."""
        if not self._wake_from_cool_park_sync():
            return False
        with self._lock:
            cur_q5 = self.present_q[:5].copy()
            cur_ee = self.kin.ee_state(cur_q5)
            tgt_ee = self.kin.ee_state(target_q5)
            needs_unfold = (
                cur_q5[2] < -20.0
                or cur_ee["pitch_deg"] > -25.0
                or cur_ee["x"] < 0.02
                or cur_ee["z"] > tgt_ee["z"] + 0.14
            )
            if not needs_unfold:
                return True
            grip_tgt = float(self.target_q[5])

        # Stage 1: Move in joint space to high tucked midpoint above target key's pan
        mid_q = np.array([target_q5[0], -85.0, 30.0, 90.0, target_q5[4], grip_tgt], dtype=np.float64)
        with self._lock:
            if self._piano_cancel.is_set() or self._shutting_down or self._faulted or not self.torque_enabled:
                return False
            self._interp_space = "joint"
            self._slew_rate_deg_s = float(self.cfg.park_deg_per_sec)
            self._pending_p_coeff = 28
            self.target_q = mid_q
            self.target_ee = self.kin.ee_state(mid_q[:5])
            self._cmd_epoch += 1
            self.status_msg = "UNFOLDING"
        self._wake_event.set()
        if not self._wait_piano_pose(mid_q[:5], tol_deg=12.0, timeout_s=5.0):
            if not self._piano_cancel.is_set():
                with self._lock:
                    self.status_msg = "UNFOLD TIMEOUT"
                    self._piano_last_error = "UNFOLD TIMEOUT"
            return False

        # Stage 2: Smooth joint-space descent from mid_q -> target_q5 (keeps min_Z >= hover, max_X <= 185mm)
        hov_q = np.concatenate([target_q5, [grip_tgt]])
        with self._lock:
            if self._piano_cancel.is_set() or self._shutting_down or self._faulted or not self.torque_enabled:
                return False
            self._interp_space = "joint"
            self._slew_rate_deg_s = float(self.cfg.park_deg_per_sec)
            self._pending_p_coeff = 28
            self.target_q = hov_q
            self.target_ee = self.kin.ee_state(target_q5)
            self._locked_z_m = float(self.target_ee["z"])
            self._cmd_epoch += 1
        self._wake_event.set()
        ok = self._wait_piano_pose(target_q5, tol_deg=4.0, timeout_s=4.5, tol_z_m=0.006, tol_xy_m=0.007)
        if not ok and not self._piano_cancel.is_set():
            with self._lock:
                self.status_msg = "UNFOLD TIMEOUT"
                self._piano_last_error = "UNFOLD TIMEOUT"
        return ok

    def _command_pose_unlocked(self, q5: np.ndarray, slew_deg_s: float, lin_m_s: float, p_coeff: int | None = None) -> bool:
        if self._piano_cancel.is_set() or self._shutting_down or self._faulted or not self.torque_enabled:
            return False
        self._slew_rate_deg_s = float(slew_deg_s)
        self._lin_speed_m_s = float(lin_m_s)
        if p_coeff is not None:
            self._pending_p_coeff = int(p_coeff)
        self._interp_space = "cartesian"
        self.target_q[:5] = q5.copy()
        self.target_ee = self.kin.ee_state(q5)
        self._cmd_epoch += 1
        return True

    def _wait_piano_pose(
        self,
        goal_q5: np.ndarray,
        tol_deg: float = 2.5,
        timeout_s: float = 0.65,
        tol_z_m: float | None = None,
        tol_xy_m: float | None = None,
        queued_rebound: bool = False,
        approach_from_above: bool = False,
    ) -> bool:
        goal_ee = self.kin.ee_state(goal_q5)
        deadline = time.monotonic() + timeout_s
        while (
            time.monotonic() < deadline
            and not self._piano_cancel.is_set()
            and not self._stop_event.is_set()
            and not self._shutting_down
        ):
            with self._lock:
                if not self.connected or not self.torque_enabled or self._faulted:
                    return False
                q_now = self.present_q[:5].copy()
                err = float(np.max(np.abs(q_now - goal_q5)))
                cmd_err = float(np.max(np.abs(self.cmd_q[:5] - goal_q5)))
                # Only blend in the front white-key lane. Both measured and
                # commanded tips must be inside the normal hover tolerance.
                if queued_rebound and self._piano_queue:
                    next_note, next_xyz, _, _ = self._piano_queue[0]
                    # A repeat reverses vertically. Require both tips inside the
                    # arrival band and the same calibrated target before reversing.
                    if (next_xyz is not None and next_note == self._piano_current_note
                            and not self.piano_cal.note_is_black(next_note)
                            and err <= tol_deg and cmd_err <= 1.2):
                        ee = self.kin.ee_state(q_now)
                        if (min(ee["z"], self.cmd_ee["z"]) >= next_xyz[2] - 0.005
                                and math.hypot(ee["x"] - next_xyz[0], ee["y"] - next_xyz[1]) <= 0.0065):
                            return True
                    if (next_xyz is not None and next_note != self._piano_current_note
                            and not self.piano_cal.note_is_black(self._piano_current_note)
                            and not self.piano_cal.note_is_black(next_note)):
                        ee = self.kin.ee_state(q_now)
                        plane = self.piano_cal.hover_plane_z(ee["x"], ee["y"])
                        if (plane is not None and err <= tol_deg
                                and min(ee["z"], self.cmd_ee["z"]) >= max(plane, next_xyz[2]) - 0.003
                                and math.hypot(ee["x"] - goal_ee["x"], ee["y"] - goal_ee["y"]) <= 0.0065):
                            return True
            if err <= tol_deg and cmd_err <= 1.2:
                if tol_z_m is None and tol_xy_m is None:
                    return True
                cur_ee = self.kin.ee_state(q_now)
                z_ok = tol_z_m is None or abs(cur_ee["z"] - goal_ee["z"]) <= tol_z_m
                # Gravity compensation can briefly overshoot upward on a hop.
                # Allow a vertical descent once centered, keeping the low bound.
                if approach_from_above and 0 < cur_ee["z"] - goal_ee["z"] <= 0.009:
                    z_ok = True
                xy_ok = tol_xy_m is None or math.hypot(cur_ee["x"] - goal_ee["x"], cur_ee["y"] - goal_ee["y"]) <= tol_xy_m
                if z_ok and xy_ok:
                    return True
            self._piano_cancel.wait(0.004)
        return False

    def _execute_strike_sync(self, depth_m: float, hold_s: float = 0.12, hover_z_override: float | None = None) -> bool:
        """Crisp, strictly vertical keystrike and rebound anchored to calibrated hover plane (zero ratcheting)."""
        base_p = 24 if self.piano_mode else 16
        with self._lock:
            if not self.connected or not self.torque_enabled or self._faulted or self._shutting_down:
                return False
            if not self.piano_mode:
                self.status_msg = "ENABLE PIANO MODE"
                return False
            meas_q5 = self.present_q[:5].copy()
            meas_ee = self.kin.ee_state(meas_q5)
            ref_q5 = self.target_q[:5].copy()
            hover_ee = self.kin.ee_state(ref_q5)
            plane_z = self.piano_cal.hover_plane_z(meas_ee["x"], meas_ee["y"])
            if plane_z is not None and hover_z_override is None and meas_ee["z"] < plane_z - 0.004:
                self.status_msg = "LIFT FIRST (R)"
                return False
            anchor_z = (
                float(hover_z_override)
                if hover_z_override is not None
                else (plane_z if plane_z is not None else self._locked_z_m)
            )
            hover_xyz = np.array([hover_ee["x"], hover_ee["y"], anchor_z], dtype=np.float64)
            pitch = float(np.clip(hover_ee["pitch_deg"], -90.0, -76.0))
            z_floor = self.z_min_m

        down_z = anchor_z - float(np.clip(depth_m, 0.008, 0.050))
        if z_floor is not None:
            down_z = max(down_z, float(z_floor))
        down_xyz = np.array([hover_xyz[0], hover_xyz[1], down_z], dtype=np.float64)

        q_hover = self._solve_piano_pose(hover_xyz, ref_q5, pitch)
        if q_hover is None:
            with self._lock:
                self.status_msg = "HOVER LIMIT"
            return False
        q_down = self._solve_piano_pose(down_xyz, q_hover, pitch)
        if q_down is None:
            with self._lock:
                self.status_msg = "STRIKE LIMIT"
            return False

        try:
            # 1) Controlled downward strike (FREEZE gravity trim during contact so key resistance never
            # corrupts trim_q, while preserving learned gravity feedforward for instant crisp rebound!)
            with self._lock:
                self._freeze_trim = True
                if not self._command_pose_unlocked(q_down, slew_deg_s=230.0, lin_m_s=0.48, p_coeff=28):
                    return False
                self.status_msg = "STRIKING"
                self.last_action = "STRIKE"
                self.last_action_ts = time.time()
            self._wake_event.set()
            if not self._wait_piano_pose(q_down, tol_deg=4.5, timeout_s=0.22):
                if self._piano_cancel.is_set():
                    return False
                with self._lock:
                    self._strike_timeouts += 1

            # 2) Brief hold so the Steinway damper stays lifted for full resonant tone
            hold_s = float(np.clip(hold_s, 0.03, 1.0))
            self._piano_cancel.wait(timeout=hold_s)
            if self._piano_cancel.is_set():
                return False

            # Keep the same gravity compensation through the rebound. Learning
            # while the key springs back biases each subsequent strike upward.
            rebound_p = 28 if self.piano_mode else 16
            with self._lock:
                if not self._command_pose_unlocked(q_hover, slew_deg_s=285.0, lin_m_s=0.62, p_coeff=rebound_p):
                    return False
            self._wake_event.set()
            rebounded = self._wait_piano_pose(q_hover, tol_deg=3.2, timeout_s=0.65, tol_z_m=0.0045,
                                              queued_rebound=hover_z_override is not None)
            if not rebounded and not self._piano_cancel.is_set():
                with self._lock:
                    cur_z = self.kin.ee_state(self.present_q[:5])["z"]
                if cur_z >= anchor_z - 0.0055:
                    rebounded = True
            with self._lock:
                if rebounded and not self._piano_cancel.is_set():
                    self._locked_z_m = float(anchor_z)
                    if self.status_msg == "STRIKING":
                        self.status_msg = "OK"
                elif not self._piano_cancel.is_set():
                    self.status_msg = "REBOUND TIMEOUT"
                    self._piano_last_error = "REBOUND TIMEOUT"
            return bool(rebounded and not self._piano_cancel.is_set())
        finally:
            with self._lock:
                self._freeze_trim = False
                self._slew_rate_deg_s = float(self.cfg.max_deg_per_sec)
                self._lin_speed_m_s = float(self.cfg.max_lin_m_per_sec)
                self._pending_p_coeff = 28 if self.piano_mode else 16
            self._wake_event.set()

    def _launch_piano_task(self, target_fn) -> bool:
        with self._lock:
            if not self.connected or not self.torque_enabled or self._faulted or self._shutting_down:
                self.status_msg = "TORQUE OFF" if not self.torque_enabled else "OFFLINE"
                return False
            if self._piano_playing:
                return False
            self._piano_playing = True
            self._piano_cancel.clear()

        def _runner() -> None:
            try:
                target_fn()
            except Exception as exc:
                logger.exception("Piano task failed: %s", exc)
                with self._lock:
                    self.status_msg = f"ERR: {exc}"
            finally:
                with self._lock:
                    self._piano_playing = False
                    self._slew_rate_deg_s = float(self.cfg.max_deg_per_sec)
                    self._lin_speed_m_s = float(self.cfg.max_lin_m_per_sec)
                    self._pending_p_coeff = 24 if self.piano_mode else 16
                self._wake_event.set()

        self._piano_thread = threading.Thread(target=_runner, name="skydrive-piano", daemon=True)
        self._piano_thread.start()
        return True

    def _ensure_safe_lift_sync(self, safe_z_m: float) -> bool:
        """If finger is genuinely below hover clearance (>5.5mm below safe_z_m), lift STRAIGHT UP in Z first."""
        with self._lock:
            cur_q5 = self.present_q[:5].copy()
            cur_ee = self.kin.ee_state(cur_q5)
            # Hysteresis > rebound tol (4.5mm) so normal rebound never triggers wasted LIFTING CLEAR
            if cur_ee["z"] >= safe_z_m - 0.0055:
                return True
            # Sync cmd_q/target_q to exact measured pose first so lift has ZERO lateral excursion!
            self.cmd_q[:5] = cur_q5.copy()
            self.target_q[:5] = cur_q5.copy()
            self.cmd_ee = cur_ee.copy()
            self.target_ee = cur_ee.copy()
            self._cmd_epoch += 1

        # Try safe_z_m + 3mm first; fall back to safe_z_m (handles C4 near wrist ceiling without lockup!)
        lift_pitch = float(np.clip(cur_ee["pitch_deg"], -88.0, -55.0))
        q_lift = None
        for extra_z in (0.003, 0.0):
            lift_xyz = np.array([cur_ee["x"], cur_ee["y"], safe_z_m + extra_z], dtype=np.float64)
            q_lift = self._solve_piano_pose(lift_xyz, cur_q5, lift_pitch)
            if q_lift is not None:
                break
        if q_lift is None:
            lift_xyz = np.array([cur_ee["x"], cur_ee["y"], safe_z_m], dtype=np.float64)
            res = self.kin.solve_ik_detailed(
                cur_q5,
                lift_xyz,
                target_pitch_deg=None,
                target_roll_deg=cur_q5[4],
                accept_pos_m=0.004,
            )
            if not (res.converged and res.q_deg[2] >= ELBOW_MIN_CARTESIAN_DEG):
                with self._lock:
                    self.status_msg = "LIFT FIRST (R)"
                    self._piano_last_error = "LIFT FIRST (R)"
                return False
            q_lift = res.q_deg.copy()
        with self._lock:
            if not self._command_pose_unlocked(q_lift, slew_deg_s=95.0, lin_m_s=0.18, p_coeff=28):
                return False
            self.status_msg = "LIFTING CLEAR"
        self._wake_event.set()
        ok = self._wait_piano_pose(q_lift, tol_deg=3.5, timeout_s=1.8, tol_z_m=0.005)
        if not ok:
            with self._lock:
                # Hold measured pose on failure so arm never keeps pulling against a hooked key
                meas_now = self.present_q.copy()
                meas_now[5] = float(self.target_q[5])
                self.target_q = meas_now.copy()
                self.cmd_q = meas_now.copy()
                ee_now = self.kin.ee_state(meas_now[:5])
                self.cmd_ee = ee_now.copy()
                self.target_ee = ee_now.copy()
                self._cmd_epoch += 1
                self.status_msg = "LIFT BLOCKED"
                self._piano_last_error = "LIFT BLOCKED"
        return ok

    def move_to_piano_xyz(
        self,
        x_m: float,
        y_m: float,
        z_m: float,
        pitch_deg: float = PIANO_VERTICAL_PITCH_DEG,
    ) -> bool:
        """Smoothly glide finger tip to exact (x, y, z) hover pose in Piano Mode (strict clearance & bounds)."""
        with self._lock:
            if not self.connected or not self.torque_enabled or self._faulted or self._shutting_down:
                return False
            if self._piano_playing:
                return False
            if not self.piano_mode:
                self.piano_mode = True
                self.kin.set_tool_offset(PIANO_V2_TOOL_OFFSET_M)
                self._pending_p_coeff = 24
            cur_ee = self.kin.ee_state(self.present_q[:5])
            plane_z = self.piano_cal.hover_plane_z(cur_ee["x"], cur_ee["y"])
            min_safe_z = max(float(z_m), plane_z) if plane_z is not None else float(z_m)
            lat_dist = math.hypot(float(x_m) - cur_ee["x"], float(y_m) - cur_ee["y"])
            if cur_ee["z"] < min_safe_z - 0.003 and lat_dist > 0.002:
                self.status_msg = "LIFT FIRST (R)"
                return False
            if plane_z is not None and float(z_m) < plane_z - 0.002:
                self.status_msg = "Z BELOW HOVER"
                return False
            if not (0.06 <= float(x_m) <= 0.23 and -0.32 <= float(y_m) <= 0.32):
                self.status_msg = "GOTO OUT OF BOUNDS"
                return False
            ref_q5 = self.target_q[:5].copy()
        xyz = np.array([float(x_m), float(y_m), float(z_m)], dtype=np.float64)
        q5 = self._solve_piano_pose(xyz, ref_q5, float(pitch_deg))
        if q5 is None:
            with self._lock:
                self.status_msg = "REACH LIMIT"
            return False
        with self._lock:
            self._locked_z_m = float(z_m)
            self._command_pose_unlocked(q5, slew_deg_s=120.0, lin_m_s=0.22, p_coeff=24)
            self.status_msg = "OK"
            self.last_action = "GOTO"
            self.last_action_ts = time.time()
        self._wake_event.set()
        return True

    def strike_key(self, key_type: str = "white", depth_mm: float | None = None, hold_ms: float = 120.0) -> bool:
        """Async crisp vertical strike-and-rebound ('white' = deeper, 'black' = shallower from safe hover)."""
        if not self.piano_mode:
            with self._lock:
                self.status_msg = "ENABLE PIANO MODE"
            return False
        depth_m = self.piano_cal.strike_depth_for(key_type) if depth_mm is None else float(depth_mm) / 1000.0
        hold_s = float(np.clip(hold_ms / 1000.0, 0.03, 1.0))
        return self._launch_piano_task(lambda: self._execute_strike_sync(depth_m, hold_s=hold_s))

    def play_notes(self, notes: list[str], bpm: float | None = None, depth_mm: float | None = None) -> bool:
        """Queue-capable async move-and-strike for calibrated piano notes (safe auto-unfold + arrival verify)."""
        if not notes:
            return False
        if not self.piano_cal.is_calibrated:
            with self._lock:
                self.status_msg = "CALIBRATE C4 & C5"
            return False

        beat_s = 60.0 / float(np.clip(95.0 if bpm is None else bpm, 30.0, 200.0))

        # Validate entire note list upfront before moving a single millimeter
        parsed_seq: list[tuple[str, np.ndarray | None, float, float]] = []
        for raw in notes:
            note = str(raw).strip().upper()
            if not note:
                continue
            if note in ("R", "REST", "-"):
                parsed_seq.append((note, None, 0.0, beat_s))
                continue
            hover_xyz = self.piano_cal.note_hover_xyz(note)
            if hover_xyz is None:
                with self._lock:
                    self.status_msg = f"INVALID NOTE: {note}"
                return False
            key_type = "black" if self.piano_cal.note_is_black(note) else "white"
            note_depth_m = self.piano_cal.strike_depth_for(key_type) if depth_mm is None else float(depth_mm) / 1000.0
            # Untimed dashboard clicks should drain as soon as the key resets.
            note_beat_s = 0.0 if bpm is None and len(notes) == 1 else beat_s
            parsed_seq.append((note, hover_xyz, note_depth_m, note_beat_s))

        if not parsed_seq:
            return False

        with self._lock:
            if not self.connected or not self.torque_enabled or self._faulted or self._shutting_down:
                self.status_msg = "TORQUE OFF" if not self.torque_enabled else "OFFLINE"
                return False
            if self._parking:
                self.status_msg = "PARKING"
                return False
            if self._piano_playing and not self._piano_draining_queue:
                # Standalone strike_key is running; don't orphan notes in queue
                return False
            if len(self._piano_queue) + len(parsed_seq) > self._piano_queue.maxlen:
                self.status_msg = "QUEUE FULL"
                return False
            for item in parsed_seq:
                self._piano_queue.append(item)
            self._piano_last_error = ""
            if self._piano_draining_queue:
                return True
            self._piano_draining_queue = True

        def _seq() -> None:
            if not self.piano_mode:
                self.set_piano_mode(True)
            base_p = 28
            try:
                while not self._piano_cancel.is_set():
                    with self._lock:
                        if not self._piano_queue:
                            self._piano_current_note = ""
                            self._piano_draining_queue = False
                            if not self._piano_cancel.is_set():
                                self.status_msg = "OK"
                            return
                        note, hover_xyz, note_depth_m, note_beat_s = self._piano_queue.popleft()
                        repeat = note == self._piano_current_note
                        self._piano_current_note = note
                    if hover_xyz is None:
                        self._piano_cancel.wait(timeout=note_beat_s)
                        continue
                    with self._lock:
                        ref_q5 = self.target_q[:5].copy()
                    q_hover = self._solve_piano_pose(hover_xyz, ref_q5, PIANO_VERTICAL_PITCH_DEG)
                    if q_hover is None:
                        with self._lock:
                            self.status_msg = f"REACH LIMIT: {note}"
                            self._piano_last_error = f"REACH LIMIT: {note}"
                        continue
                    # Automatically unfold safely if parked or folded behind base
                    if not self._ensure_unfolded_sync(q_hover):
                        with self._lock:
                            self._piano_queue.clear()
                        return
                    if not self._ensure_safe_lift_sync(float(hover_xyz[2])):
                        with self._lock:
                            self._piano_queue.clear()
                        return
                    with self._lock:
                        cur_ee = self.kin.ee_state(self.present_q[:5])
                    dist_m = float(np.linalg.norm(hover_xyz - np.array([cur_ee["x"], cur_ee["y"], cur_ee["z"]])))
                    travel_timeout = max(0.85, dist_m / 0.16 + 0.55)
                    t_start = time.monotonic()
                    with self._lock:
                        # A repeat can reuse the rebound target if it still matches.
                        # Keep the arrival check, including measured XY and Z.
                        reuse = repeat and np.allclose(self.target_q[:5], q_hover, atol=0.01)
                        if not reuse and not self._command_pose_unlocked(q_hover, slew_deg_s=240.0, lin_m_s=0.45, p_coeff=base_p):
                            return
                        self._locked_z_m = float(hover_xyz[2])
                        qlen = len(self._piano_queue)
                        self.status_msg = f"PLAY {note}" if qlen == 0 else f"PLAY {note} (+{qlen})"
                        self.last_action = f"NOTE {note}"
                        self.last_action_ts = time.time()
                    self._wake_event.set()
                    arrived = self._wait_piano_pose(
                        q_hover, tol_deg=3.5, timeout_s=travel_timeout, tol_z_m=0.005, tol_xy_m=0.0065,
                        approach_from_above=not self.piano_cal.note_is_black(note),
                    )
                    if not arrived:
                        if self._piano_cancel.is_set():
                            return
                        with self._lock:
                            cur_z = self.kin.ee_state(self.present_q[:5])["z"]
                            self.status_msg = f"HOVER TIMEOUT: {note}"
                            self._piano_last_error = f"HOVER TIMEOUT: {note}"
                        # Soft XY timeout while safely high: skip this note instead of wiping the whole tune!
                        if cur_z >= float(hover_xyz[2]) - 0.006:
                            continue
                        with self._lock:
                            self._piano_queue.clear()
                        return
                    hold_s = max(0.055, min(0.12, note_beat_s * 0.14))
                    if not self._execute_strike_sync(note_depth_m, hold_s=hold_s, hover_z_override=float(hover_xyz[2])):
                        with self._lock:
                            cur_z = self.kin.ee_state(self.present_q[:5])["z"]
                        if cur_z < float(hover_xyz[2]) - 0.006 or self._piano_cancel.is_set():
                            with self._lock:
                                self._piano_queue.clear()
                            return
                        continue
                    with self._lock:
                        self._piano_notes_played += 1
                    rem = note_beat_s - (time.monotonic() - t_start)
                    if rem > 0.02 and not self._piano_cancel.is_set():
                        self._piano_cancel.wait(timeout=rem)
            finally:
                with self._lock:
                    self._piano_current_note = ""
                    self._piano_draining_queue = False

        ok = self._launch_piano_task(_seq)
        if not ok:
            with self._lock:
                self._piano_draining_queue = False
                self._piano_queue.clear()
        return ok

    def get_state(self) -> dict[str, Any]:
        with self._lock:
            cur_ee = self.kin.ee_state(self.present_q[:5])
            tgt_ee = self.target_ee
            max_err_deg = float(np.max(np.abs(self.target_q[:5] - self.present_q[:5])))
            grip_err = abs(float(self.target_q[5] - self.present_q[5]))
            tip_err_mm = math.sqrt(
                (tgt_ee["x"] - cur_ee["x"]) ** 2
                + (tgt_ee["y"] - cur_ee["y"]) ** 2
                + (tgt_ee["z"] - cur_ee["z"]) ** 2
            ) * 1000.0
            goal_q = np.clip(
                self.cmd_q + self.trim_q,
                self.present_q - MAX_LEAD_DEG,
                self.present_q + MAX_LEAD_DEG,
            )
            push_mm = (cur_ee["z"] - self.kin.ee_state(goal_q[:5])["z"]) * 1000.0
            arm_cmd_rem = float(np.max(np.abs(self.target_q[:5] - self.cmd_q[:5])))
            grip_cmd_rem = abs(float(self.target_q[5] - self.cmd_q[5]))
            arm_vel = float(np.max(np.abs(self._smooth_vel_deg_s[:5])))
            grip_vel = abs(float(self._smooth_vel_deg_s[5]))
            moving = bool(
                self.torque_enabled
                and (arm_cmd_rem > 0.35 or grip_cmd_rem > 1.5 or arm_vel > 3.5 or grip_vel > 10.0)
            )
            return {
                "connected": self.connected,
                "mock": self.cfg.mock,
                "torque": self.torque_enabled,
                "step_level": self.step_level,
                "step_preset": STEP_PRESETS[self.step_level],
                "xy_yaw_deg": self.xy_yaw_deg,
                "z_min_mm": None if self.z_min_m is None else round(self.z_min_m * 1000.0, 1),
                "status": self.status_msg,
                "moving": moving,
                "max_err_deg": round(max_err_deg, 1),
                "tip_err_mm": round(tip_err_mm, 1),
                "push_mm": round(push_mm, 1),
                "control_hz": round(self._actual_hz, 1),
                "tick_ms": round(self._last_tick_ms, 1),
                "last_action": self.last_action,
                "piano_mode": self.piano_mode,
                "piano_playing": self._piano_playing,
                "piano_queue_len": len(self._piano_queue),
                "piano_current_note": self._piano_current_note,
                "piano_notes_played": self._piano_notes_played,
                "piano_last_error": self._piano_last_error,
                "cool_parked": self._cool_parked,
                "max_temp_c": self._max_temp_c,
                "servo_temps": dict(self._servo_temps),
                "servo_hw_status": dict(self._servo_hw_status),
                "piano_cal": self.piano_cal.to_dict(),
                "ee": {
                    "x_mm": round(cur_ee["x"] * 1000.0, 1),
                    "y_mm": round(cur_ee["y"] * 1000.0, 1),
                    "z_mm": round(cur_ee["z"] * 1000.0, 1),
                    "pitch_deg": round(cur_ee["pitch_deg"], 1),
                    "roll_deg": round(cur_ee["roll_deg"], 1),
                    "grip_pct": round(float(self.present_q[5]), 1),
                },
                "target_ee": {
                    "x_mm": round(tgt_ee["x"] * 1000.0, 1),
                    "y_mm": round(tgt_ee["y"] * 1000.0, 1),
                    "z_mm": round(tgt_ee["z"] * 1000.0, 1),
                    "pitch_deg": round(tgt_ee["pitch_deg"], 1),
                    "roll_deg": round(tgt_ee["roll_deg"], 1),
                    "grip_pct": round(float(self.target_q[5]), 1),
                },
                "joints": {j: round(float(self.present_q[i]), 1) for i, j in enumerate(ALL_JOINTS)},
                "target_joints": {j: round(float(self.target_q[i]), 1) for i, j in enumerate(ALL_JOINTS)},
                "cmd_joints": {j: round(float(self.cmd_q[i]), 1) for i, j in enumerate(ALL_JOINTS)},
                "strike_timeouts": self._strike_timeouts,
                "trim_joints": {j: round(float(self.trim_q[i]), 1) for i, j in enumerate(ALL_JOINTS)},
                "goal_joints": {j: round(float(goal_q[i]), 1) for i, j in enumerate(ALL_JOINTS)},
            }
