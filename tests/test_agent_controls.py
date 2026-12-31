"""Comprehensive agent-style verification for Skydrive IK controls.

Tests full workspace reach, lateral A/D motion at maximum extension,
closed-loop W/A/S/D/R/F navigation to 20 diverse 3D targets, and xy_yaw rotations.
"""

from __future__ import annotations

import math
import numpy as np

from skydrive.robot import RobotConfig, RobotController


def _make_rc(xy_yaw: float = 0.0) -> RobotController:
    rc = RobotController(RobotConfig(mock=True, xy_yaw_deg=xy_yaw))
    rc.connected = True
    rc.torque_enabled = True
    return rc


def _step_and_settle(rc: RobotController, **kwargs) -> tuple[dict[str, float], str]:
    rc.apply_ik_step(**kwargs)
    for _ in range(45):
        rc._tick(0.02)
    return rc.kin.ee_state(rc.present_q[:5]), rc.status_msg


def test_full_forward_and_lateral_at_max_extension() -> None:
    rc = _make_rc()
    rc.step_level = "med"

    # Drive W x 26 from HOME (med=9mm): should smoothly unfold past 365mm to > 430mm
    ee = rc.target_ee
    for _ in range(26):
        ee, _ = _step_and_settle(rc, dx=1.0, label="W")
    assert ee["x"] * 1000.0 > 430.0, f"Forward reach too short: x={ee['x']*1000:.1f}mm"

    # Now AT MAX EXTENSION, press A (LEFT) x 15: must move cleanly left!
    y_start = ee["y"] * 1000.0
    for _ in range(15):
        ee, st = _step_and_settle(rc, dy=1.0, label="A")
    y_left = ee["y"] * 1000.0
    assert y_left - y_start > 110.0, f"A (LEFT) failed at max extension: y={y_start:.1f}->{y_left:.1f}mm (status={st})"

    # Now press D (RIGHT) x 15: must return cleanly right!
    for _ in range(15):
        ee, st = _step_and_settle(rc, dy=-1.0, label="D")
    y_right = ee["y"] * 1000.0
    assert y_left - y_right > 110.0, f"D (RIGHT) failed at max extension: y={y_left:.1f}->{y_right:.1f}mm (status={st})"

    # Now press S (BACK) x 16: must retract smoothly back!
    x_ext = ee["x"] * 1000.0
    for _ in range(16):
        ee, st = _step_and_settle(rc, dx=-1.0, label="S")
    assert x_ext - ee["x"] * 1000.0 > 120.0, f"S (BACK) failed from max extension: x={x_ext:.1f}->{ee['x']*1000:.1f}mm"


def test_agent_closed_loop_navigation_20_targets() -> None:
    """Simulate an agent (like Skydive) tapping only W/A/S/D/R/F to reach 20 3D targets."""
    targets = [
        ("near_center_low",   (0.110,  0.000, 0.025)),
        ("mid_center_low",    (0.240,  0.000, 0.025)),
        ("far_center_low",    (0.410,  0.000, 0.030)),
        ("far_center_mid",    (0.420,  0.000, 0.100)),
        ("far_center_high",   (0.390,  0.000, 0.210)),
        ("mid_left_low",      (0.220,  0.180, 0.030)),
        ("mid_right_low",     (0.220, -0.180, 0.030)),
        ("far_left_mid",      (0.320,  0.240, 0.080)),
        ("far_right_mid",     (0.320, -0.240, 0.080)),
        ("close_left_low",    (0.120,  0.120, 0.025)),
        ("close_right_low",   (0.120, -0.120, 0.025)),
        ("side_left_mid",     (0.060,  0.280, 0.090)),
        ("side_right_mid",    (0.060, -0.280, 0.090)),
        ("high_center",       (0.240,  0.000, 0.240)),
        ("high_left",         (0.200,  0.180, 0.200)),
        ("high_right",        (0.200, -0.180, 0.200)),
        ("pick_front_left",   (0.340,  0.150, 0.022)),
        ("pick_front_right",  (0.340, -0.150, 0.022)),
        ("very_far_left",     (0.350,  0.220, 0.060)),
        ("very_far_right",    (0.350, -0.220, 0.060)),
    ]

    rc = _make_rc()
    failures = []
    for name, (gx, gy, gz) in targets:
        rc.go_home()
        for _ in range(50):
            rc._tick(0.02)

        for _step in range(80):
            ee = rc.kin.ee_state(rc.present_q[:5])
            ex, ey, ez = gx - ee["x"], gy - ee["y"], gz - ee["z"]
            dist = math.sqrt(ex * ex + ey * ey + ez * ez)
            if dist < 0.008:
                break

            # Choose step level like a human/agent
            rc.step_level = "coarse" if dist > 0.07 else ("med" if dist > 0.022 else "fine")

            # Pick largest-error axis
            ax = max((abs(ex), "x"), (abs(ey), "y"), (abs(ez), "z"))[1]
            if ax == "x":
                _step_and_settle(rc, dx=1.0 if ex > 0 else -1.0)
            elif ax == "y":
                _step_and_settle(rc, dy=1.0 if ey > 0 else -1.0)
            else:
                _step_and_settle(rc, dz=1.0 if ez > 0 else -1.0)

        ee = rc.kin.ee_state(rc.present_q[:5])
        err_mm = math.sqrt((gx - ee["x"]) ** 2 + (gy - ee["y"]) ** 2 + (gz - ee["z"]) ** 2) * 1000.0
        if err_mm > 12.0:
            failures.append((name, err_mm, rc.status_msg))

    assert not failures, f"Agent failed to reach {len(failures)}/20 targets: {failures}"


def test_xy_yaw_all_orientations() -> None:
    for yaw, expected in [
        (0.0,   ( 1,  0)),
        (90.0,  ( 0,  1)),
        (180.0, (-1,  0)),
        (270.0, ( 0, -1)),
    ]:
        rc = _make_rc(xy_yaw=yaw)
        ee0 = rc.target_ee.copy()
        ee1, st = _step_and_settle(rc, dx=1.0, label="W")
        dx = ee1["x"] - ee0["x"]
        dy = ee1["y"] - ee0["y"]
        assert dx * expected[0] + dy * expected[1] > 0.006, f"yaw={yaw}: W moved ({dx*1000:.1f}, {dy*1000:.1f})mm ({st})"


if __name__ == "__main__":
    test_full_forward_and_lateral_at_max_extension()
    print("test_full_forward_and_lateral_at_max_extension: PASS")
    test_agent_closed_loop_navigation_20_targets()
    print("test_agent_closed_loop_navigation_20_targets (20/20 targets): PASS")
    test_xy_yaw_all_orientations()
    print("test_xy_yaw_all_orientations: PASS")
