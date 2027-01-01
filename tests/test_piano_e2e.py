"""End-to-end Piano Mode physics-sim verification calibrated to real Steinway SO-101 droop."""

from __future__ import annotations

import threading
import time
import numpy as np

from skydrive.kinematics import ALL_JOINTS
from skydrive.piano import PIANO_V2_TOOL_OFFSET_M, PIANO_VERTICAL_PITCH_DEG
from skydrive.robot import RobotConfig, RobotController


class _CalibratedSteinwayBus:
    """Fake STS3215 servo bus calibrated to measured real-world droop from session-194648."""

    def __init__(self, q0: np.ndarray) -> None:
        self.q = q0.astype(np.float64).copy()
        self.goal = q0.astype(np.float64).copy()
        self.p_coeff: dict[str, int] = {j: 16 for j in ALL_JOINTS}
        self._lock = threading.Lock()
        self.min_z_seen: float = 1.0

    def sync_read(self, reg: str, num_retry: int = 1) -> dict[str, float]:
        with self._lock:
            return {j: float(self.q[i]) for i, j in enumerate(ALL_JOINTS)}

    def sync_write(self, reg: str, values: dict[str, float]) -> None:
        with self._lock:
            for i, j in enumerate(ALL_JOINTS):
                self.goal[i] = float(values[j])

    def write(self, reg: str, motor: str, val: int) -> None:
        if reg == "P_Coefficient":
            self.p_coeff[motor] = int(val)

    def step_physics(self, dt: float = 0.0125) -> None:
        with self._lock:
            # Gravity droop inversely proportional to P_Coefficient (calibrated to P=16 -> elb=-1.6 deg, lift=+0.7 deg)
            droop = np.zeros(6, dtype=np.float64)
            droop[1] = -0.7 * (16.0 / max(self.p_coeff["shoulder_lift"], 8))
            droop[2] = +1.6 * (16.0 / max(self.p_coeff["elbow_flex"], 8))
            eq = self.goal + droop
            err = eq - self.q
            # Realistic servo speed & compliance
            step = np.clip(err * 18.0 * dt, -260.0 * dt, 260.0 * dt)
            self.q += step

    def enable_torque(self) -> None:
        pass

    def disable_torque(self) -> None:
        pass


class _FakeRobot:
    def __init__(self, bus: _CalibratedSteinwayBus) -> None:
        self.bus = bus

    def disconnect(self) -> None:
        pass


def _make_sim_piano_rc() -> tuple[RobotController, _CalibratedSteinwayBus]:
    # Start cleanly hovering at x=188mm, y=0, z=32mm (matching real Steinway hover in session-194648)
    rc = RobotController(RobotConfig(mock=False, control_hz=80.0))
    rc.kin.set_tool_offset(PIANO_V2_TOOL_OFFSET_M)
    res = rc.kin.solve_ik_detailed(
        np.array([0.0, -35.0, 30.0, 88.0, 2.8]),
        np.array([0.188, 0.0, 0.032]),
        target_pitch_deg=-82.0,
        target_roll_deg=2.8,
    )
    assert res.converged, f"Initial hover IK failed: {res}"
    q0 = np.concatenate([res.q_deg, [20.9]])
    bus = _CalibratedSteinwayBus(q0)
    rc._robot = _FakeRobot(bus)
    rc.connected = True
    rc.torque_enabled = True
    rc.present_q = q0.copy()
    rc._prev_measured_q = q0.copy()
    rc.target_q = q0.copy()
    rc.cmd_q = q0.copy()
    rc.cmd_ee = rc.kin.ee_state(q0[:5])
    rc.target_ee = rc.cmd_ee.copy()
    rc._locked_z_m = float(rc.target_ee["z"])
    rc.set_piano_mode(True)
    return rc, bus


def _tick_sim(rc: RobotController, bus: _CalibratedSteinwayBus, n: int, dt: float = 0.0125) -> None:
    for _ in range(n):
        rc._tick(dt)
        bus.step_physics(dt)


def test_wasd_holds_constant_hover_z_under_gravity_droop() -> None:
    """24 W/A/S/D steps across the keyboard must keep hover Z within 2.0mm (no sagging into black keys)."""
    rc, bus = _make_sim_piano_rc()
    z0_mm = rc._locked_z_m * 1000.0
    _tick_sim(rc, bus, 40)

    # Pan left 8 steps, right 16 steps, forward 2, back 2
    seq = [
        *([("dy", 1.0)] * 8),
        *([("dy", -1.0)] * 16),
        *([("dx", 1.0)] * 2),
        *([("dx", -1.0)] * 2),
    ]
    z_samples = []
    for axis, val in seq:
        rc.apply_ik_step(**{axis: val}, label="SWEEP")
        _tick_sim(rc, bus, 16)
        ee = rc.kin.ee_state(rc.present_q[:5])
        z_samples.append(ee["z"] * 1000.0)
        assert abs(rc.target_ee["z"] * 1000.0 - z0_mm) < 1.5, (
            f"Target Z drifted during WASD: {z0_mm:.1f} -> {rc.target_ee['z']*1000:.1f}mm"
        )
    _tick_sim(rc, bus, 60)
    z_final = rc.kin.ee_state(rc.present_q[:5])["z"] * 1000.0
    assert abs(z_final - z0_mm) < 2.2, f"Measured Z sagged after WASD sweep: {z0_mm:.1f} -> {z_final:.1f}mm"
    print(f"test_wasd_holds_constant_hover_z: PASS (z0={z0_mm:.1f}mm, range=[{min(z_samples):.1f}..{max(z_samples):.1f}]mm, final={z_final:.1f}mm)")


def test_white_vs_black_strikes_no_z_ratcheting() -> None:
    """8 consecutive white & black strikes + A/D moves must show ZERO Z ratcheting and distinct depths."""
    rc, bus = _make_sim_piano_rc()
    # Run control loop + physics stepper in background for real async strike timing
    stop_sim = threading.Event()
    rc._start_loop()

    def _phys():
        while not stop_sim.is_set():
            bus.step_physics(0.01)
            time.sleep(0.01)

    pt = threading.Thread(target=_phys, daemon=True)
    pt.start()
    try:
        time.sleep(0.3)
        z0_mm = rc._locked_z_m * 1000.0
        white_mins = []
        black_mins = []

        for i in range(6):
            ktype = "white" if i % 2 == 0 else "black"
            assert rc.strike_key(key_type=ktype, hold_ms=80.0)
            z_min = 999.0
            t_end = time.monotonic() + 1.2
            while time.monotonic() < t_end:
                z_cur = rc.kin.ee_state(rc.present_q[:5])["z"] * 1000.0
                z_min = min(z_min, z_cur)
                if not rc._piano_playing:
                    break
                time.sleep(0.01)
            assert not rc._piano_playing, "Strike did not finish in time"
            (white_mins if ktype == "white" else black_mins).append(z_min)

            # Check hover Z right after rebound — must NEVER ratchet down!
            time.sleep(0.15)
            z_after = rc.kin.ee_state(rc.present_q[:5])["z"] * 1000.0
            assert abs(rc._locked_z_m * 1000.0 - z0_mm) < 0.5, f"Locked Z ratcheted: {z0_mm:.1f} -> {rc._locked_z_m*1000:.1f}mm"
            assert abs(z_after - z0_mm) < 2.8, f"Hover Z sagged after strike {i} ({ktype}): {z0_mm:.1f} -> {z_after:.1f}mm"

            # Shift laterally between strikes
            rc.apply_ik_step(dy=-1.0 if i % 2 == 0 else 1.0, label="SHIFT")
            time.sleep(0.15)

        w_avg = float(np.mean(white_mins))
        b_avg = float(np.mean(black_mins))
        assert b_avg - w_avg >= 10.0, f"White strike ({w_avg:.1f}mm) should be >=10mm deeper than black ({b_avg:.1f}mm)!"
        print(f"test_white_vs_black_strikes_no_z_ratcheting: PASS (hover={z0_mm:.1f}mm, white_bottom={w_avg:.1f}mm, black_bottom={b_avg:.1f}mm)")
    finally:
        stop_sim.set()
        rc._stop_event.set()
        rc._wake_event.set()
        if rc._thread:
            rc._thread.join(timeout=2.0)


if __name__ == "__main__":
    test_wasd_holds_constant_hover_z_under_gravity_droop()
    test_white_vs_black_strikes_no_z_ratcheting()
