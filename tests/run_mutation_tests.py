"""Targeted mutation testing harness for Skydrive kinematics and robot controller."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PYTHON = sys.executable
TESTS = ["tests/test_session_replay.py", "tests/test_agent_controls.py", "tests/test_trajectories.py"]

MUTANTS = [
    # --- kinematics.py ---
    ("kin_signed_pitch_fold", "skydrive/kinematics.py",
     "return float(-(q_deg[1] + q_deg[2] + q_deg[3]))",
     "return float(-abs(q_deg[1] + q_deg[2] + q_deg[3]))"),
    ("kin_pitch_row_sign", "skydrive/kinematics.py",
     "pitch_row = np.array([0.0, -pitch_weight, -pitch_weight, -pitch_weight], dtype=np.float64)",
     "pitch_row = np.array([0.0, pitch_weight, pitch_weight, pitch_weight], dtype=np.float64)"),
    ("kin_active_set_disabled", "skydrive/kinematics.py",
     "free &= ~newly_blocked",
     "break"),
    ("kin_accept_pos_loose", "skydrive/kinematics.py",
     "converged = pos_err <= accept_pos_m and (",
     "converged = pos_err <= 0.05 and ("),

    # --- robot.py: synchronized slew & trajectory ---
    ("robot_unsync_slew", "skydrive/robot.py",
     "if max_ratio > 1.0:\n        out[:5] += d[:5] / max_ratio",
     "if max_ratio > 1.0:\n        out[:5] += np.clip(d[:5], -max_step[:5], max_step[:5])"),
    ("robot_elbow_flip_guard_off", "skydrive/robot.py",
     "if res.q_deg[2] < ELBOW_MIN_CARTESIAN_DEG:\n            return False",
     "if False:\n            return False"),
    ("robot_branch_reconcile_off", "skydrive/robot.py",
     "if float(np.max(np.abs(tgt_q[:5] - cmd_q[:5]))) > 3.0:",
     "if False:"),
    ("robot_cmd_ee_resync_off", "skydrive/robot.py",
     "if not np.allclose(clipped_q[:5], cmd_q[:5]):\n                cmd_q = clipped_q\n                cmd_ee = self.kin.ee_state(cmd_q[:5])",
     "cmd_q = clipped_q"),

    # --- robot.py: contact, floor, reversal, backlog, lag ---
    ("robot_contact_guard_off", "skydrive/robot.py",
     'and (meas_ee["z"] - cur_ee["z"]) > 0.015',
     "and False"),
    ("robot_contact_ignores_push_m", "skydrive/robot.py",
     "and push_m > 0.010",
     "and True"),
    ("robot_stale_upward_trim_frozen", "skydrive/robot.py",
     "trim_q[1:4] = np.minimum(trim_q[1:4], np.maximum(prev_trim[1:4], 0.0))",
     "trim_q[1:4] = np.minimum(trim_q[1:4], prev_trim[1:4])"),
    ("robot_reversal_dimensional_bug", "skydrive/robot.py",
     'if rz != 0.0 and (cur_ee["z"] - cmd_ee["z"]) * rz < 0.0 and abs(cur_ee["z"] - cmd_ee["z"]) > 0.002:',
     'if rz != 0.0 and (cur_ee["z"] - cmd_ee["z"]) * rz < -0.002:'),
    ("robot_backlog_cap_off", "skydrive/robot.py",
     "if lead_dist > max_backlog_m:",
     "if False:"),
    ("robot_lag_check_uses_target_not_cmd", "skydrive/robot.py",
     "cmd_lag = np.abs(self.cmd_q[:5] - self.present_q[:5])",
     "cmd_lag = np.abs(self.target_q[:5] - self.present_q[:5])"),
    ("robot_z_floor_default_15mm", "skydrive/robot.py",
     "z_min_m: float | None = None",
     "z_min_m: float | None = 0.015"),

    # --- robot.py: pitch relaxation, partial pitch, edge slide ---
    ("robot_pitch_relax_off", "skydrive/robot.py",
     "if chosen is None:\n                        for pw, max_p_err in ((0.015, 25.0), (0.0, 180.0)):",
     "if False:\n                        for pw, max_p_err in ((0.015, 25.0), (0.0, 180.0)):"),
    ("robot_partial_pitch_off", "skydrive/robot.py",
     "for frac in (1.0, 0.5, 0.25):\n                        cand_pitch =",
     "for frac in (1.0,):\n                        cand_pitch ="),
    ("robot_edge_slide_off", "skydrive/robot.py",
     "if chosen is None and (rx != 0.0 or ry != 0.0):",
     "if False and (rx != 0.0 or ry != 0.0):"),

    # --- robot.py: gripper preservation & release_hold & xy_yaw ---
    ("robot_home_drops_grip", "skydrive/robot.py",
     "home_goal[5] = float(self.target_q[5])",
     "home_goal[5] = 50.0"),
    ("robot_park_drops_grip", "skydrive/robot.py",
     "park_goal[5] = float(self.target_q[5])",
     "park_goal[5] = 50.0"),
    ("robot_moving_ignores_grip", "skydrive/robot.py",
     "and (arm_cmd_rem > 0.35 or grip_cmd_rem > 1.5 or arm_vel > 3.5 or grip_vel > 10.0)",
     "and (arm_cmd_rem > 0.35 or arm_vel > 3.5)"),
    ("robot_moving_uses_static_tip_err", "skydrive/robot.py",
     "and (arm_cmd_rem > 0.35 or grip_cmd_rem > 1.5 or arm_vel > 3.5 or grip_vel > 10.0)",
     "and (max_err_deg > 1.8 or tip_err_mm > 3.5 or grip_err > 3.0)"),
    ("robot_xy_yaw_ignored", "skydrive/robot.py",
     "return dx * c - dy * s, dx * s + dy * c",
     "return dx, dy"),
    ("robot_release_hold_noop", "skydrive/robot.py",
     "self.target_q = self.cmd_q.copy()",
     "pass"),
    (
        "robot_trim_deadband_off",
        "skydrive/robot.py",
        "TRIM_DEADBAND_DEG = 1.2",
        "TRIM_DEADBAND_DEG = 0.0",
    ),
]


def main() -> int:
    killed, survived, skipped = [], [], []
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp) / "repo"
        shutil.copytree(ROOT, work, ignore=shutil.ignore_patterns(".git", "__pycache__", "*.pyc"))
        env = os.environ.copy()
        env["PYTHONPATH"] = str(work)

        for name, rel_path, target, replacement in MUTANTS:
            fpath = work / rel_path
            orig = fpath.read_text(encoding="utf-8")
            if target not in orig:
                skipped.append(name)
                continue
            fpath.write_text(orig.replace(target, replacement, 1), encoding="utf-8")
            try:
                mut_killed = False
                for t in TESTS:
                    res = subprocess.run(
                        [PYTHON, str(work / t)],
                        cwd=str(work),
                        env=env,
                        capture_output=True,
                        text=True,
                        timeout=20,
                    )
                    if res.returncode != 0:
                        mut_killed = True
                        break
                (killed if mut_killed else survived).append(name)
            except subprocess.TimeoutExpired:
                killed.append(name)
            finally:
                fpath.write_text(orig, encoding="utf-8")

    total = len(killed) + len(survived)
    print(f"Mutation score: {len(killed)}/{total} ({100.0 * len(killed) / max(total, 1):.1f}%) | skipped={len(skipped)}")
    if survived:
        print("SURVIVED:")
        for s in survived:
            print(f"  - {s}")
    if skipped:
        print("SKIPPED:", skipped)
    return 0 if not survived and not skipped else 1


if __name__ == "__main__":
    raise SystemExit(main())
