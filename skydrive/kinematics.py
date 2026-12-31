"""Pure-NumPy Forward and Inverse Kinematics for the SO-ARM101 5-DOF arm (+ gripper).

Parses the official `so101_new_calib.urdf` kinematic chain directly so link offsets,
joint axes, and joint limits match the LeRobot SO-101 calibration convention.

Control parameterization (natural 5-DOF decomposition):
  - Position (x, y, z) in base_link frame (meters)
  - Gripper pitch (degrees, -90 = pointing straight down, 0 = horizontal forward)
  - Wrist roll (degrees, directly drives wrist_roll joint)
"""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ARM_JOINTS: tuple[str, ...] = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
)
ALL_JOINTS: tuple[str, ...] = (*ARM_JOINTS, "gripper")

DEFAULT_URDF_PATH = Path(__file__).resolve().parent.parent / "assets" / "so101_new_calib.urdf"


@dataclass(frozen=True)
class JointSpec:
    name: str
    joint_type: str
    parent: str
    child: str
    origin_xyz: np.ndarray
    origin_rpy: np.ndarray
    axis: np.ndarray
    lower_rad: float
    upper_rad: float


def _rpy_to_matrix(rpy: np.ndarray) -> np.ndarray:
    """URDF fixed-axis XYZ (roll, pitch, yaw) -> 3x3 rotation matrix."""
    r, p, y = float(rpy[0]), float(rpy[1]), float(rpy[2])
    cr, sr = math.cos(r), math.sin(r)
    cp, sp = math.cos(p), math.sin(p)
    cy, sy = math.cos(y), math.sin(y)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]], dtype=np.float64)
    ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]], dtype=np.float64)
    rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return rz @ ry @ rx


def _axis_angle_to_matrix(axis: np.ndarray, angle: float) -> np.ndarray:
    """Rodrigues rotation matrix for unit axis and angle in radians."""
    norm = float(np.linalg.norm(axis))
    if norm < 1e-12 or abs(angle) < 1e-15:
        return np.eye(3, dtype=np.float64)
    u = axis / norm
    ux, uy, uz = float(u[0]), float(u[1]), float(u[2])
    c = math.cos(angle)
    s = math.sin(angle)
    t = 1.0 - c
    return np.array(
        [
            [c + ux * ux * t, ux * uy * t - uz * s, ux * uz * t + uy * s],
            [uy * ux * t + uz * s, c + uy * uy * t, uy * uz * t - ux * s],
            [uz * ux * t - uy * s, uz * uy * t + ux * s, c + uz * uz * t],
        ],
        dtype=np.float64,
    )


def _make_transform(xyz: np.ndarray, rot: np.ndarray) -> np.ndarray:
    t = np.eye(4, dtype=np.float64)
    t[:3, :3] = rot
    t[:3, 3] = xyz
    return t


class SO101Kinematics:
    """Forward and damped-least-squares inverse kinematics for SO-ARM101."""

    def __init__(
        self,
        urdf_path: str | Path = DEFAULT_URDF_PATH,
        tip_link: str = "gripper_frame_link",
    ) -> None:
        self.urdf_path = Path(urdf_path)
        self.tip_link = tip_link
        self.chain = self._load_chain(self.urdf_path, tip_link)
        self.active_joints = [j for j in self.chain if j.joint_type == "revolute"]
        self.joint_names = [j.name for j in self.active_joints]
        if tuple(self.joint_names) != ARM_JOINTS:
            raise ValueError(f"Expected active joints {ARM_JOINTS}, got {tuple(self.joint_names)}")

        self.lower_deg = np.rad2deg([j.lower_rad for j in self.active_joints])
        self.upper_deg = np.rad2deg([j.upper_rad for j in self.active_joints])
        # Precompute static origin transforms
        self._origin_T = [_make_transform(j.origin_xyz, _rpy_to_matrix(j.origin_rpy)) for j in self.chain]

    @staticmethod
    def _load_chain(urdf_path: Path, tip_link: str) -> list[JointSpec]:
        tree = ET.parse(urdf_path)
        root = tree.getroot()
        by_child: dict[str, JointSpec] = {}
        for j_el in root.findall("joint"):
            name = j_el.attrib["name"]
            jtype = j_el.attrib["type"]
            parent = j_el.find("parent").attrib["link"]  # type: ignore[union-attr]
            child = j_el.find("child").attrib["link"]  # type: ignore[union-attr]
            origin_el = j_el.find("origin")
            xyz = (
                np.fromstring(origin_el.attrib.get("xyz", "0 0 0"), sep=" ")
                if origin_el is not None
                else np.zeros(3)
            )
            rpy = (
                np.fromstring(origin_el.attrib.get("rpy", "0 0 0"), sep=" ")
                if origin_el is not None
                else np.zeros(3)
            )
            axis_el = j_el.find("axis")
            axis = (
                np.fromstring(axis_el.attrib.get("xyz", "0 0 1"), sep=" ")
                if axis_el is not None
                else np.array([0.0, 0.0, 1.0])
            )
            limit_el = j_el.find("limit")
            lower = float(limit_el.attrib.get("lower", -math.pi)) if limit_el is not None else -math.pi
            upper = float(limit_el.attrib.get("upper", math.pi)) if limit_el is not None else math.pi
            by_child[child] = JointSpec(
                name=name,
                joint_type=jtype,
                parent=parent,
                child=child,
                origin_xyz=xyz,
                origin_rpy=rpy,
                axis=axis,
                lower_rad=lower,
                upper_rad=upper,
            )

        chain: list[JointSpec] = []
        cur = tip_link
        while cur in by_child:
            spec = by_child[cur]
            chain.append(spec)
            cur = spec.parent
        chain.reverse()
        if not chain or chain[0].parent != "base_link":
            raise ValueError(f"Could not trace kinematic chain from base_link to {tip_link}")
        return chain

    def forward_kinematics(self, q_deg: np.ndarray) -> np.ndarray:
        """Compute 4x4 transform of gripper_frame_link in base_link frame."""
        q_rad = np.deg2rad(np.asarray(q_deg, dtype=np.float64))
        T = np.eye(4, dtype=np.float64)
        idx = 0
        for spec, T_orig in zip(self.chain, self._origin_T, strict=True):
            T = T @ T_orig
            if spec.joint_type == "revolute":
                R_q = _axis_angle_to_matrix(spec.axis, float(q_rad[idx]))
                T = T @ _make_transform(np.zeros(3), R_q)
                idx += 1
        return T

    def ee_state(self, q_deg: np.ndarray) -> dict[str, float]:
        """Return end-effector position (m) and gripper pitch/roll (deg).

        In `so101_new_calib.urdf`, `gripper_frame_link`'s local +Z axis points
        along the gripper fingers toward the tip (confirmed from URDF origin
        z=-0.0981 with rpy=(0, pi, 0)).
        Pitch is the elevation angle of the gripper approach vector:
          -90 deg = pointing straight down (-Z in base_link)
            0 deg = pointing horizontally outward
          +90 deg = pointing straight up (+Z in base_link)
        """
        q = np.asarray(q_deg, dtype=np.float64)
        T = self.forward_kinematics(q)
        pos = T[:3, 3]
        approach = T[:3, 2]  # local +Z of gripper_frame_link
        horiz = math.hypot(float(approach[0]), float(approach[1]))
        pitch_deg = math.degrees(math.atan2(float(approach[2]), horiz))
        return {
            "x": float(pos[0]),
            "y": float(pos[1]),
            "z": float(pos[2]),
            "pitch_deg": float(pitch_deg),
            "roll_deg": float(q[4]),
        }

    def clamp_joints(self, q_deg: np.ndarray) -> np.ndarray:
        return np.clip(np.asarray(q_deg, dtype=np.float64), self.lower_deg, self.upper_deg)

    def solve_ik(
        self,
        q_init_deg: np.ndarray,
        target_xyz: np.ndarray,
        target_pitch_deg: float | None = None,
        target_roll_deg: float | None = None,
        max_iters: int = 40,
        pos_tol_m: float = 1e-4,
        pitch_tol_deg: float = 0.25,
        damping: float = 1e-2,
        pitch_weight: float = 0.08,
    ) -> tuple[np.ndarray, bool, float]:
        """Solve 4-DOF position + pitch IK for joints 0..3 and set wrist_roll directly.

        Returns:
            (q_sol_deg, converged, pos_error_m)
        """
        q = self.clamp_joints(np.asarray(q_init_deg, dtype=np.float64).copy())
        if target_roll_deg is not None:
            q[4] = float(np.clip(target_roll_deg, self.lower_deg[4], self.upper_deg[4]))

        tgt_pos = np.asarray(target_xyz, dtype=np.float64)
        eps_rad = 1e-4
        eps_deg = math.degrees(eps_rad)

        for _ in range(max_iters):
            st = self.ee_state(q)
            cur_pos = np.array([st["x"], st["y"], st["z"]], dtype=np.float64)
            err_pos = tgt_pos - cur_pos
            pos_norm = float(np.linalg.norm(err_pos))

            if target_pitch_deg is not None:
                err_pitch_rad = math.radians(target_pitch_deg - st["pitch_deg"])
                if pos_norm < pos_tol_m and abs(math.degrees(err_pitch_rad)) < pitch_tol_deg:
                    return q, True, pos_norm
                err = np.array([err_pos[0], err_pos[1], err_pos[2], pitch_weight * err_pitch_rad])
                m = 4
            else:
                if pos_norm < pos_tol_m:
                    return q, True, pos_norm
                err = err_pos
                m = 3

            # Finite-difference Jacobian w.r.t. radians over joints 0..3 (well-conditioned)
            J = np.zeros((m, 4), dtype=np.float64)
            for j in range(4):
                q_p = q.copy()
                q_p[j] += eps_deg
                st_p = self.ee_state(q_p)
                J[0, j] = (st_p["x"] - st["x"]) / eps_rad
                J[1, j] = (st_p["y"] - st["y"]) / eps_rad
                J[2, j] = (st_p["z"] - st["z"]) / eps_rad
                if target_pitch_deg is not None:
                    J[3, j] = pitch_weight * math.radians(st_p["pitch_deg"] - st["pitch_deg"]) / eps_rad

            # Damped least squares: dq_rad = J^T (J J^T + lambda^2 I)^-1 err
            A = J @ J.T + (damping**2) * np.eye(m, dtype=np.float64)
            dq_deg = np.rad2deg(J.T @ np.linalg.solve(A, err))
            # Limit per-iteration step for stability
            max_step = 15.0
            scale = float(np.max(np.abs(dq_deg)))
            if scale > max_step:
                dq_deg *= max_step / scale
            q[:4] = np.clip(q[:4] + dq_deg, self.lower_deg[:4], self.upper_deg[:4])

        st = self.ee_state(q)
        final_err = float(np.linalg.norm(tgt_pos - np.array([st["x"], st["y"], st["z"]])))
        return q, final_err < 3e-3, final_err
