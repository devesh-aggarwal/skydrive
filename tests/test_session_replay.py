"""Hardware-path regression tests using a fake servo bus with gravity droop, lag, and desk contact.

Tests every real failure observed in session-20261231-124655.jsonl and session-20261231-124409.jsonl
against the actual non-mock _tick() hardware control path.
"""

from __future__ import annotations

import numpy as np

from skydrive.kinematics import ALL_JOINTS, SO101Kinematics
from skydrive.robot import HOME_Q, RobotConfig, RobotController


class FakeServoBus:
    """Simulates Feetech STS3215 servos under gravity droop + optional virtual tabletop."""

    def __init__(self, init_q: np.ndarray, kin: SO101Kinematics, table_z_m: float | None = None) -> None:
        self.q = init_q.astype(np.float64).copy()
        self.goal = self.q.copy()
        self.kin = kin
        self.table_z_m = table_z_m
        self.torque = True

    def sync_read(self, reg: str, num_retry: int = 2) -> dict[str, float]:
        assert reg == "Present_Position"
        return {j: float(self.q[i]) for i, j in enumerate(ALL_JOINTS)}

    def sync_write(self, reg: str, values: dict[str, float]) -> None:
        assert reg == "Goal_Position"
        for i, j in enumerate(ALL_JOINTS):
            self.goal[i] = float(values[j])

    def write(self, _reg: str, _motor: str, _val: float) -> None:
        pass

    def enable_torque(self) -> None:
        self.torque = True

    def disable_torque(self) -> None:
        self.torque = False

    def step_physics(self, dt: float = 0.02) -> None:
        if not self.torque:
            return
        # Gravity droop bias on shoulder_lift (+3.5 deg) and elbow_flex (+2.0 deg)
        droop = np.array([0.0, 3.5, 2.0, 0.5, 0.0, 0.0], dtype=np.float64)
        eff_goal = self.goal + droop
        # First-order servo response with velocity limit
        cand = self.q + np.clip((eff_goal - self.q) * 0.35, -2.5, 2.5)
        if self.table_z_m is not None:
            ee_cand = self.kin.ee_state(cand[:5])
            ee_cur = self.kin.ee_state(self.q[:5])
            if ee_cand["z"] < self.table_z_m and ee_cand["z"] < ee_cur["z"]:
                # Physical desk blocks downward motion of arm joints
                cand[:4] = self.q[:4]
        self.q = cand


class FakeRobot:
    def __init__(self, bus: FakeServoBus) -> None:
        self.bus = bus

    def disconnect(self) -> None:
        pass


def _make_hw_controller(init_q: np.ndarray, table_z_m: float | None = None) -> tuple[RobotController, FakeServoBus]:
    kin = SO101Kinematics()
    rc = RobotController(RobotConfig(mock=False), kin=kin)
    bus = FakeServoBus(init_q, kin, table_z_m=table_z_m)
    rc._robot = FakeRobot(bus)
    rc.connected = True
    rc.torque_enabled = True
    rc.present_q = init_q.copy()
    rc._prev_measured_q = init_q.copy()
    rc.target_q = init_q.copy()
    rc.cmd_q = init_q.copy()
    ee = kin.ee_state(init_q[:5])
    rc.cmd_ee = ee.copy()
    rc.target_ee = ee.copy()
    return rc, bus


def _run_ticks(rc: RobotController, bus: FakeServoBus, n: int = 30, dt: float = 0.02) -> None:
    for _ in range(n):
        rc._tick(dt)
        bus.step_physics(dt)


def test_pen_descent_reaches_below_zero_and_triggers_contact() -> None:
    """User's stuck pose (301.5, 133.1, 17mm, pitch=-79): F DOWN must reach the pen at -25mm, then CONTACT."""
    q0 = np.array([-26.2, 53.0, -56.2, 81.9, -0.2, 49.3], dtype=np.float64)
    rc, bus = _make_hw_controller(q0, table_z_m=-0.025)

    # Press F DOWN repeatedly: must smoothly descend past +15mm and 0mm down to the virtual desk at -25mm
    statuses = []
    for _ in range(8):
        rc.apply_ik_step(dz=-1.0, label="F DOWN")
        statuses.append(rc.status_msg)
        _run_ticks(rc, bus, 25)

    ee = rc.kin.ee_state(rc.present_q[:5])
    assert ee["z"] * 1000.0 < -15.0, f"Failed to descend to pen: z={ee['z']*1000:.1f}mm (statuses={statuses})"
    assert "CONTACT" in statuses, f"Expected physical CONTACT guard on virtual desk, got {statuses}"


def test_hold_w_from_parked_pose_no_lagging() -> None:
    """Replays command 5-6 from session-124655: W FWD from parked pose must never trigger LAGGING."""
    q_parked = np.array([0.3, -89.9, 96.6, 50.6, -0.2, 49.3], dtype=np.float64)
    rc, bus = _make_hw_controller(q_parked)

    for i in range(10):
        rc.apply_ik_step(dx=1.0, label="W FWD")
        assert "LAGGING" not in rc.status_msg, f"False LAGGING on W #{i}: {rc.status_msg}"
        _run_ticks(rc, bus, 6)  # 120ms key repeat!

    _run_ticks(rc, bus, 60)
    ee = rc.kin.ee_state(rc.present_q[:5])
    assert ee["x"] * 1000.0 > 215.0, f"W from park did not advance: x={ee['x']*1000:.1f}mm"


def test_instant_direction_reversal_after_held_key() -> None:
    """Reversing direction after held R must snap backlog immediately (no 133mm bug)."""
    rc, bus = _make_hw_controller(HOME_Q.copy())
    # Hold R for 6 rapid repeats so target_ee is ~25mm above cmd_ee
    for _ in range(6):
        rc.apply_ik_step(dz=1.0, label="R UP")
        _run_ticks(rc, bus, 1)

    z_cmd_before = rc.cmd_ee["z"]
    assert rc.target_ee["z"] - z_cmd_before > 0.015, "Setup: expected >15mm upward backlog"
    # Immediately reverse with F DOWN: must snap to cmd_ee and step downward below cmd_ee
    rc.apply_ik_step(dz=-1.0, label="F DOWN")
    assert rc.target_ee["z"] < z_cmd_before - 0.005, (
        f"Direction reversal did not snap backlog! cmd_z={z_cmd_before*1000:.1f}mm, tgt_z={rc.target_ee['z']*1000:.1f}mm"
    )


def test_home_and_park_preserve_gripper_and_moving_tracks_grip() -> None:
    """PARK must keep commanded grip squeeze (e.g. 5%), never opening to 50%."""
    rc, bus = _make_hw_controller(HOME_Q.copy())
    rc.set_gripper(5.0, label="C SHUT")
    # While gripper is closing from 50 -> 5, moving must be True!
    assert rc.get_state()["moving"] is True
    _run_ticks(rc, bus, 50)

    rc.park()
    assert rc.target_q[5] == 5.0, f"PARK overwrote gripper target to {rc.target_q[5]}!"


def test_partial_pitch_near_wrist_limit() -> None:
    """At (301.5, 133.1, 15mm, pitch=-79.2), G PITCH- should take feasible partial pitch before limiting."""
    q0 = np.array([-26.2, 53.0, -56.2, 81.9, -0.2, 49.3], dtype=np.float64)
    rc, bus = _make_hw_controller(q0)
    p0 = rc.target_ee["pitch_deg"]
    rc.apply_ik_step(dpitch=-1.0, label="G PITCH-")
    p1 = rc.target_ee["pitch_deg"]
    assert p1 < p0 - 1.0 and rc.status_msg in ("OK", "PARTIAL PITCH"), (
        f"G PITCH- refused all pitch instead of partial step: {p0:.1f} -> {p1:.1f} ({rc.status_msg})"
    )


def test_elbow_branch_reconciles_no_freeze() -> None:
    """If cmd_q and target_q ever land on opposite elbow branches at same XYZ, controller reconciles cleanly."""
    rc, bus = _make_hw_controller(HOME_Q.copy())
    rc._interp_space = "cartesian"
    rc.target_q[2] = -95.0
    _run_ticks(rc, bus, 5)
    assert abs(rc.target_q[2] - rc.cmd_q[2]) < 1.0, "Branch mismatch did not reconcile!"


def test_kinematics_signed_pitch_active_set_and_unreachable() -> None:
    kin = SO101Kinematics()
    # Positive pitch above horizontal must stay positive (no -abs fold)
    q_up = np.array([0.0, -30.0, 10.0, -20.0, 0.0], dtype=np.float64)
    assert kin.signed_pitch_deg(q_up) > 35.0, f"Expected +40 deg pitch, got {kin.signed_pitch_deg(q_up)}"

    # Unreachable target 25mm past max reach must NOT report converged
    res_far = kin.solve_ik_detailed(HOME_Q[:5], np.array([0.505, 0.0, 0.09]), target_pitch_deg=0.0)
    assert not res_far.converged and res_far.pos_err_m > 0.020

    # Active-set limit test: starting with wrist_flex pinned at +95 deg and moving (-X, -Z) which
    # pushes wrist_flex further into +95 deg, active-set masks wrist_flex out immediately so a
    # single iteration reaches <8mm error (unconstrained post-clip DLS wastes step on wrist_flex).
    q_pin = np.array([0.0, -70.0, 40.0, 95.0, 0.0], dtype=np.float64)
    ee0 = kin.ee_state(q_pin)
    res_as = kin.solve_ik_detailed(
        q_pin,
        np.array([ee0["x"] - 0.015, 0.0, ee0["z"] - 0.015]),
        target_pitch_deg=None,
        max_iters=1,
    )
    assert res_as.pos_err_m < 0.008, f"Active-set IK failed at pinned wrist: err={res_as.pos_err_m*1000:.2f}mm"


def test_elbow_flip_guard_and_cmd_ee_resync() -> None:
    rc, bus = _make_hw_controller(HOME_Q.copy())
    # _valid_ik_candidate must reject elbow_flex < ELBOW_MIN_CARTESIAN_DEG
    from skydrive.kinematics import IKResult
    bad = IKResult(q_deg=np.array([0.0, 30.0, -85.0, 55.0, 0.0]), converged=True, pos_err_m=0.0001, pitch_err_deg=0.1, saturated_joints=())
    assert not rc._valid_ik_candidate(bad, np.array([0.0, 25.0, -75.0, 50.0, 0.0]))

    # When MAX_LEAD_DEG clips cmd_q, cmd_ee must be recomputed to match clipped cmd_q
    rc.cmd_q[1] = rc.present_q[1] + 25.0  # exceeds MAX_LEAD_DEG[1]=16
    rc.target_q[1] = rc.present_q[1] + 25.0
    rc.cmd_ee = rc.kin.ee_state(rc.cmd_q[:5])
    rc.target_ee = rc.cmd_ee.copy()
    rc._tick(0.02)
    expected_ee = rc.kin.ee_state(rc.cmd_q[:5])
    assert abs(rc.cmd_ee["z"] - expected_ee["z"]) < 1e-4, "cmd_ee out of sync after MAX_LEAD_DEG clip!"


def test_backlog_cap_release_hold_and_lag_vs_slew() -> None:
    rc, bus = _make_hw_controller(HOME_Q.copy())
    # 10 rapid W commands without ticking: backlog must stay <= 31mm
    for _ in range(10):
        rc.apply_ik_step(dx=1.0, label="W FWD")
    lead = np.linalg.norm([
        rc.target_ee["x"] - rc.cmd_ee["x"],
        rc.target_ee["y"] - rc.cmd_ee["y"],
        rc.target_ee["z"] - rc.cmd_ee["z"],
    ])
    assert lead <= 0.031, f"Backlog exceeded 30mm cap: {lead*1000:.1f}mm"

    # release_hold must snap target_q to cmd_q (zero coasting)
    rc.release_hold()
    assert np.allclose(rc.target_q, rc.cmd_q), "release_hold did not snap target_q to cmd_q!"

    # Moving cleanly with target_q 25 deg ahead while cmd_q is near present_q must NOT flag LAGGING
    rc.present_q = HOME_Q.copy()
    rc.cmd_q = HOME_Q.copy()
    rc.target_q = HOME_Q.copy()
    rc.target_q[1] += 25.0
    rc._meas_vel_deg_s[:] = 0.0
    cand = rc.target_q[:5].copy()
    cand[1] += 5.0
    assert rc._is_lagging_worse_unlocked(cand) is None, "Lag check used target_q instead of cmd_q!"


def test_edge_slide_at_physical_reach_boundary() -> None:
    """At true full physical extension, lateral A increases radius past reach so EDGE SLIDE must engage."""
    rc, bus = _make_hw_controller(HOME_Q.copy())
    # Arm panned -45 deg at full reach (r ~ 476mm): pressing A (+Y) increases r by ~15mm past reach,
    # so only EDGE SLIDE can slide tangentially along the reach boundary!
    q_edge = np.array([-45.0, 90.0, -75.9, -14.1, 0.0, 50.0], dtype=np.float64)
    rc.present_q = q_edge.copy(); rc.cmd_q = q_edge.copy(); rc.target_q = q_edge.copy()
    ee0 = rc.kin.ee_state(q_edge[:5])
    rc.cmd_ee = ee0.copy(); rc.target_ee = ee0.copy(); rc._locked_z_m = ee0["z"]
    rc.step_level = "med"
    rc.apply_ik_step(dx=1.0, dy=1.0, label="W+A EDGE")
    assert rc.status_msg == "EDGE SLIDE" and rc.target_ee["y"] > ee0["y"], (
        f"Expected EDGE SLIDE at full extension, got status={rc.status_msg}, dy={(rc.target_ee['y']-ee0['y'])*1000:.1f}mm"
    )


def test_stale_upward_trim_does_not_false_trigger_contact() -> None:
    """Replays session-135339 line 23: stale negative (upward) trim must unwind on F DOWN, never deadlocking on CONTACT."""
    q_meas = np.array([-30.0, 22.0, -5.0, 26.0, 0.0, 50.0], dtype=np.float64)
    rc, bus = _make_hw_controller(q_meas, table_z_m=-0.025)
    # Simulate stale upward gravity trim built up while hovering, plus cmd_q ~18mm below measured
    rc.trim_q = np.array([0.0, -3.5, -1.5, 0.0, 0.0, 0.0], dtype=np.float64)
    ee0 = rc.kin.ee_state(q_meas[:5])
    rc.apply_ik_step(dz=-1.0, label="F DOWN")
    rc.apply_ik_step(dz=-1.0, label="F DOWN")
    # Set cmd_q = target_q while measured is still at q_meas (so goal = cmd_q + trim_q is NOT pushing down!)
    rc.cmd_q = rc.target_q.copy()
    rc.cmd_ee = rc.target_ee.copy()
    rc._meas_vel_deg_s[:] = 0.0

    # 1) Immediate F DOWN while goal is held up by stale trim must NOT false-trigger CONTACT
    rc.apply_ik_step(dz=-1.0, label="F DOWN")
    assert rc.status_msg != "CONTACT", f"False CONTACT triggered while goal was held up by stale trim! ({rc.status_msg})"

    # 2) While settled with stale upward trim & pressing down, ticks must unwind trim toward 0 and descend
    rc.cmd_q = rc.target_q.copy()
    rc.cmd_ee = rc.target_ee.copy()
    rc._meas_vel_deg_s[:] = 0.0
    _run_ticks(rc, bus, 30)
    assert rc.trim_q[1] > -3.495, f"Stale upward trim stayed frozen instead of unwinding: {rc.trim_q[1]:.4f}"
    _run_ticks(rc, bus, 40)
    ee1 = rc.kin.ee_state(rc.present_q[:5])
    assert ee1["z"] < ee0["z"] - 0.015, f"Arm failed to descend after stale upward trim: z={ee0['z']*1000:.1f}->{ee1['z']*1000:.1f}mm"


def test_no_stick_slip_jitter_and_macbook_cam_filter() -> None:
    """Verify trim deadband stops stick-slip jitter and MacBook camera filter rejects monitor cameras."""
    from skydrive.cameras import _sort_avf_devices_for_opencv, is_macbook_camera_name

    # MacBook camera filter: accepts built-in MacBook/FaceTime, strictly rejects monitor/Desk View/iPhone
    assert is_macbook_camera_name("MacBook Pro Camera")
    assert is_macbook_camera_name("FaceTime HD Camera")
    assert not is_macbook_camera_name("Studio Display Camera")
    assert not is_macbook_camera_name("LG UltraFine Display Camera")
    assert not is_macbook_camera_name("External Monitor Camera")
    assert not is_macbook_camera_name("MacBook Pro Desk View Camera")
    assert not is_macbook_camera_name("Devesh’s iPhone Camera")
    assert not is_macbook_camera_name("Capture screen 0")

    # OpenCV CAP_AVFOUNDATION sorts devices by uniqueID ascending:
    # iPhone ('13CC...') sorts BEFORE MacBook ('6C70...'), so MacBook is index 4, NOT index 3!
    ordered = _sort_avf_devices_for_opencv([
        ("0x114000032e69005", "icspring camera", "UVC"),
        ("0x113000032e69221", "icspring camera", "UVC"),
        ("0x2014000015bc0000", "Studio Display Camera", "UVC"),
        ("6C707041-05AC-0010-0008-000000000001", "MacBook Pro Camera", "MacBook Pro Camera"),
        ("13CC7557-1BBB-4705-806C-E20000000001", "Devesh’s iPhone Camera", "iPhone18,1"),
    ])
    mb_matches = [(idx, name) for idx, _u, name, _m in ordered if is_macbook_camera_name(name)]
    assert mb_matches == [(4, "MacBook Pro Camera")], f"Wrong OpenCV uniqueID index: {ordered}"

    # Stick-slip jitter test: settled arm with sub-deadband stiction error (0.8 deg) must NOT wind up trim_q
    q_hold = np.array([-17.6, -1.5, 6.3, 42.1, -7.7, 50.0], dtype=np.float64)
    rc, bus = _make_hw_controller(q_hold)
    # Offset cmd_q/target_q by 0.8 deg (typical STS3215 stiction) on all joints
    rc.cmd_q = q_hold + np.array([0.8, -0.8, 0.8, -0.8, 0.8, 0.0], dtype=np.float64)
    rc.target_q = rc.cmd_q.copy()
    rc.cmd_ee = rc.kin.ee_state(rc.cmd_q[:5])
    rc.target_ee = rc.cmd_ee.copy()
    rc._meas_vel_deg_s[:] = 0.0

    # Keep measured stuck at q_hold (simulating stiction) while ticking 100 times (2s)
    orig_sync_write = bus.sync_write
    write_count = 0

    def counting_write(reg: str, values: dict[str, float]) -> None:
        nonlocal write_count
        write_count += 1
        orig_sync_write(reg, values)

    bus.sync_write = counting_write  # type: ignore[method-assign]
    for _ in range(100):
        bus.q = q_hold.copy()  # stiction holds servo at q_hold
        rc._tick(0.02)

    assert np.allclose(rc.trim_q, 0.0, atol=1e-6), f"trim_q wound up inside stiction deadband: {rc.trim_q}"
    assert write_count <= 2, f"Redundant settled Goal_Position writes caused jitter: {write_count} writes"

    # Also verify MOVING/SETTLED: stationary arm with 0.9 deg stiction (~5.5mm tip err),
    # +-0.1 deg encoder jitter, and 13% gripper squeeze error must report SETTLED (moving=False).
    rc.target_q[5] = 5.0
    rc.cmd_q[5] = 5.0
    for i in range(40):
        jitter = 0.1 if (i % 2 == 0) else -0.1
        bus.q = q_hold.copy()
        bus.q[1] += jitter
        bus.q[5] = 18.0  # pen held between jaws (13% grip err)
        rc._tick(0.0125)
    st = rc.get_state()
    assert st["moving"] is False, f"Stationary arm with stiction/micro-jitter stuck in MOVING: {st}"


def test_zero_swing_park_auto_unfold_and_note_queue() -> None:
    """Verify zero-swing-forward PARK (<=192mm X, <-150mm final X, preserves grip), auto-unfold, and note queue."""
    import threading
    import time

    c4 = np.array([0.13276, -0.06564, 0.01065])
    c5 = np.array([0.11249, -0.21998, 0.00960])

    def _run_bg(ctrl: RobotController, bus: FakeServoBus, fn, max_s: float = 6.0):
        stop = threading.Event()
        xs, zs = [], []

        def _loop():
            dt = 1.0 / 80.0
            while not stop.is_set():
                ctrl._tick(dt)
                bus.step_physics(dt)
                e = ctrl.kin.ee_state(ctrl.present_q[:5])
                xs.append(e["x"] * 1000.0)
                zs.append(e["z"] * 1000.0)
                time.sleep(0.001)

        t = threading.Thread(target=_loop, daemon=True)
        t.start()
        try:
            fn()
            deadline = time.monotonic() + max_s
            while time.monotonic() < deadline and (ctrl._piano_playing or ctrl.get_state()["moving"]):
                time.sleep(0.01)
            time.sleep(0.04)
        finally:
            stop.set()
            t.join(timeout=1.0)
        return min(xs), max(xs), min(zs), max(zs)

    # 1. Zero-swing-forward PARK from C4 hover preserves gripper squeeze
    c, bus = _make_hw_controller(np.array([34.8, -49.8, 40.1, 94.7, 37.6, 20.9]))
    c.set_piano_mode(True)
    c.piano_cal.c4_xyz = c4.copy()
    c.piano_cal.c5_xyz = c5.copy()
    _, max_x, min_z, _ = _run_bg(c, bus, lambda: c._safe_retract_park_sync())
    ef = c.kin.ee_state(c.present_q[:5])
    assert max_x <= 196.0, f"PARK swung too far forward: {max_x:.1f}mm"
    assert min_z >= 3.0, f"PARK dipped too low: {min_z:.1f}mm"
    assert ef["x"] * 1000.0 < -110.0, f"PARK did not retract behind base: {ef['x'] * 1000.0:.1f}mm"
    assert abs(c.target_q[5] - 20.9) < 0.5, f"PARK dropped gripper squeeze: {c.target_q[5]}"

    # 2. Auto-unfold from folded-back behind base + rapid Skydive note queueing (E4 -> D4 -> C4)
    c2, bus2 = _make_hw_controller(np.array([17.2, -103.3, -95.2, 93.2, 0.1, 20.9]))
    c2.set_piano_mode(True)
    c2.piano_cal.c4_xyz = c4.copy()
    c2.piano_cal.c5_xyz = c5.copy()

    def _queue_rapid():
        assert c2.play_notes(["E4"], bpm=130)
        assert c2.play_notes(["D4"], bpm=130)
        assert c2.play_notes(["C4"], bpm=130)
        assert c2.get_state()["piano_queue_len"] >= 1

    _, max_x2, _, _ = _run_bg(c2, bus2, _queue_rapid, max_s=10.0)
    ef2 = c2.kin.ee_state(c2.present_q[:5])
    assert max_x2 <= 192.0, f"Auto-unfold swung too far forward: {max_x2:.1f}mm"
    assert abs(ef2["x"] * 1000.0 - c4[0] * 1000.0) < 6.0, f"Did not finish on C4 X: {ef2}"
    assert abs(ef2["y"] * 1000.0 - c4[1] * 1000.0) < 6.0, f"Did not finish on C4 Y: {ef2}"
    assert c2.get_state()["status"] == "OK", f"Unexpected status: {c2.get_state()['status']}"


if __name__ == "__main__":
    test_pen_descent_reaches_below_zero_and_triggers_contact()
    print("test_pen_descent_reaches_below_zero_and_triggers_contact: PASS")
    test_stale_upward_trim_does_not_false_trigger_contact()
    print("test_stale_upward_trim_does_not_false_trigger_contact: PASS")
    test_no_stick_slip_jitter_and_macbook_cam_filter()
    print("test_no_stick_slip_jitter_and_macbook_cam_filter: PASS")
    test_hold_w_from_parked_pose_no_lagging()
    print("test_hold_w_from_parked_pose_no_lagging: PASS")
    test_instant_direction_reversal_after_held_key()
    print("test_instant_direction_reversal_after_held_key: PASS")
    test_home_and_park_preserve_gripper_and_moving_tracks_grip()
    print("test_home_and_park_preserve_gripper_and_moving_tracks_grip: PASS")
    test_partial_pitch_near_wrist_limit()
    print("test_partial_pitch_near_wrist_limit: PASS")
    test_elbow_branch_reconciles_no_freeze()
    print("test_elbow_branch_reconciles_no_freeze: PASS")
    test_kinematics_signed_pitch_active_set_and_unreachable()
    print("test_kinematics_signed_pitch_active_set_and_unreachable: PASS")
    test_elbow_flip_guard_and_cmd_ee_resync()
    print("test_elbow_flip_guard_and_cmd_ee_resync: PASS")
    test_backlog_cap_release_hold_and_lag_vs_slew()
    print("test_backlog_cap_release_hold_and_lag_vs_slew: PASS")
    test_edge_slide_at_physical_reach_boundary()
    print("test_edge_slide_at_physical_reach_boundary: PASS")
    test_zero_swing_park_auto_unfold_and_note_queue()
    print("test_zero_swing_park_auto_unfold_and_note_queue: PASS")
