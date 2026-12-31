"""Offline regression tests for Cartesian IK trajectory smoothness and workspace safety."""

from __future__ import annotations

import numpy as np

from skydrive.kinematics import SO101Kinematics
from skydrive.robot import HOME_Q, RobotConfig, RobotController

TEST_POSES = [
    ("HOME", [0.245, 0.0, 0.091], -60.0),
    ("EXTENDED_MID", [0.330, 0.0, 0.090], -60.0),
    ("EXTENDED_LOW", [0.320, 0.0, 0.035], -70.0),
    ("EXTENDED_HIGH", [0.310, 0.0, 0.160], -45.0),
    ("CLOSE_LOW", [0.150, 0.0, 0.030], -85.0),
    ("CLOSE_MID", [0.170, 0.0, 0.090], -65.0),
    ("LEFT_EXTENDED", [0.240, 0.180, 0.080], -60.0),
    ("RIGHT_LOW", [0.220, -0.160, 0.035], -75.0),
    ("VERTICAL_GRIP", [0.210, 0.0, 0.060], -90.0),
    ("CURLED_UNDER", [0.160, 0.0, 0.035], -100.0),
]

DIRECTIONS = [
    ("W", dict(dx=1.0)),
    ("S", dict(dx=-1.0)),
    ("A", dict(dy=1.0)),
    ("D", dict(dy=-1.0)),
    ("R", dict(dz=1.0)),
    ("F", dict(dz=-1.0)),
    ("T", dict(dpitch=1.0)),
    ("G", dict(dpitch=-1.0)),
]


def test_cartesian_trajectories_no_dip_or_wrong_way() -> None:
    kin = SO101Kinematics()
    rc = RobotController(RobotConfig(mock=True))
    rc.connected = True
    rc.torque_enabled = True

    tested = 0
    for pname, xyz, pitch in TEST_POSES:
        res = kin.solve_ik_detailed(HOME_Q[:5], np.array(xyz), target_pitch_deg=pitch)
        assert res.converged, f"Setup pose {pname} unreachable"
        q_start = np.append(res.q_deg, 50.0)

        for level in ("fine", "med", "coarse"):
            rc.step_level = level
            for dname, kwargs in DIRECTIONS:
                rc.present_q = q_start.copy()
                rc.target_q = q_start.copy()
                rc.cmd_q = q_start.copy()
                ee0 = kin.ee_state(q_start[:5])
                rc.cmd_ee = ee0.copy()
                rc.target_ee = ee0.copy()
                rc._interp_space = "cartesian"
                rc._vel_ramp = 0.0

                rc.apply_ik_step(**kwargs, label=dname)
                if "LIMIT" in rc.status_msg or "FLOOR" in rc.status_msg:
                    continue
                tested += 1

                xs = [ee0["x"] * 1000.0]
                zs = [ee0["z"] * 1000.0]
                for _ in range(80):
                    rc._tick(0.02)
                    e = kin.ee_state(rc.present_q[:5])
                    xs.append(e["x"] * 1000.0)
                    zs.append(e["z"] * 1000.0)

                z_dip = min(zs) - min(zs[0], zs[-1])
                z_over = max(zs) - max(zs[0], zs[-1])
                assert z_dip > -1.5, f"{pname} {level} {dname} dipped {z_dip:.2f}mm"
                assert z_over < 1.5, f"{pname} {level} {dname} overshot {z_over:.2f}mm"

                if "dx" in kwargs:
                    delta = [x - xs[0] for x in xs]
                    wrong = min(delta) if kwargs["dx"] > 0 else -max(delta)
                    assert wrong > -1.0, f"{pname} {level} {dname} moved wrong way {wrong:.2f}mm"
                if "dz" in kwargs:
                    delta = [z - zs[0] for z in zs]
                    wrong = min(delta) if kwargs["dz"] > 0 else -max(delta)
                    assert wrong > -1.0, f"{pname} {level} {dname} moved wrong way {wrong:.2f}mm"

    assert tested > 150


if __name__ == "__main__":
    test_cartesian_trajectories_no_dip_or_wrong_way()
    print("All trajectory regression assertions PASSED!")
