"""Pure-NumPy Forward and Inverse Kinematics for the SO-ARM101 5-DOF arm (+ gripper).

Parses the official `so101_new_calib.urdf` kinematic chain directly so link offsets,
joint axes, and joint limits match the LeRobot SO-101 calibration convention.

Control parameterization (natural 5-DOF decomposition):
  - Position (x, y, z) in base_link frame (meters)
  - Gripper pitch (degrees, signed: -90 = pointing straight down, 0 = horizontal
    outward, < -90 = curled under past vertical)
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


@dataclass(frozen=True)
class IKResult:
    q_deg: np.ndarray
    converged: bool
    pos_err_m: float
    pitch_err_deg: float
    saturated_joints: tuple[str, ...]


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
    """Forward and analytical active-set DLS inverse kinematics for SO-ARM101."""

    def __init__(
        self,
        urdf_path: str | Path = DEFAULT_URDF_PATH,
        tip_link: str = "gripper_frame_link",
        tool_offset_m: tuple[float, float, float] = (0.0, 0.0, 0.0),
    ) -> None:
        self.urdf_path = Path(urdf_path)
        self.tip_link = tip_link
        self.tool_offset_m = np.asarray(tool_offset_m, dtype=np.float64).reshape(3)
        self.chain = self._load_chain(self.urdf_path, tip_link)
        self.active_joints = [j for j in self.chain if j.joint_type == "revolute"]
        self.joint_names = [j.name for j in self.active_joints]
        if tuple(self.joint_names) != ARM_JOINTS:
            raise ValueError(f"Expected active joints {ARM_JOINTS}, got {tuple(self.joint_names)}")

        self.lower_deg = np.rad2deg([j.lower_rad for j in self.active_joints])
        self.upper_deg = np.rad2deg([j.upper_rad for j in self.active_joints])
        self._origin_T = [_make_transform(j.origin_xyz, _rpy_to_matrix(j.origin_rpy)) for j in self.chain]
        self._unit_axes = [
            j.axis / max(float(np.linalg.norm(j.axis)), 1e-12) for j in self.chain
        ]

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

    def set_tool_offset(self, offset_m: tuple[float, float, float] | np.ndarray) -> None:
        """Set a local tool-tip offset (m) expressed in gripper_frame_link coordinates."""
        self.tool_offset_m = np.asarray(offset_m, dtype=np.float64).reshape(3)

    def _fk_and_pos_jacobian(self, q_deg: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Single-pass FK position (3,) and analytical position Jacobian (3, 4) w.r.t. radians."""
        q_rad = np.deg2rad(np.asarray(q_deg, dtype=np.float64))
        T = np.eye(4, dtype=np.float64)
        p_joints = np.empty((4, 3), dtype=np.float64)
        z_joints = np.empty((4, 3), dtype=np.float64)
        idx = 0
        for spec, T_orig, u_axis in zip(self.chain, self._origin_T, self._unit_axes, strict=True):
            T = T @ T_orig
            if spec.joint_type == "revolute":
                if idx < 4:
                    p_joints[idx] = T[:3, 3]
                    z_joints[idx] = T[:3, :3] @ u_axis
                R_q = _axis_angle_to_matrix(u_axis, float(q_rad[idx]))
                T = T @ _make_transform(np.zeros(3), R_q)
                idx += 1
        if np.any(self.tool_offset_m):
            p_ee = (T[:3, 3] + T[:3, :3] @ self.tool_offset_m).copy()
        else:
            p_ee = T[:3, 3].copy()
        J_pos = np.cross(z_joints, p_ee - p_joints).T  # shape (3, 4)
        return p_ee, J_pos

    def forward_kinematics(self, q_deg: np.ndarray) -> np.ndarray:
        """Compute 4x4 transform of gripper_frame_link (shifted by tool_offset_m) in base_link frame."""
        q_rad = np.deg2rad(np.asarray(q_deg, dtype=np.float64))
        T = np.eye(4, dtype=np.float64)
        idx = 0
        for spec, T_orig, u_axis in zip(self.chain, self._origin_T, self._unit_axes, strict=True):
            T = T @ T_orig
            if spec.joint_type == "revolute":
                R_q = _axis_angle_to_matrix(u_axis, float(q_rad[idx]))
                T = T @ _make_transform(np.zeros(3), R_q)
                idx += 1
        if np.any(self.tool_offset_m):
            T = T.copy()
            T[:3, 3] = T[:3, 3] + T[:3, :3] @ self.tool_offset_m
        return T

    @staticmethod
    def signed_pitch_deg(q_deg: np.ndarray) -> float:
        """Signed gripper pitch in the radial plane (deg).

        In `so101_new_calib.urdf`, shoulder_lift, elbow_flex, and wrist_flex share
        parallel pitch axes such that pitch = -(shoulder_lift + elbow_flex + wrist_flex):
          -90 deg = pointing straight down (-Z)
            0 deg = pointing horizontally outward
          <-90 deg = curled under past vertical (no singularity or folding at -90 deg)
        """
        return float(-(q_deg[1] + q_deg[2] + q_deg[3]))

    def ee_state(self, q_deg: np.ndarray) -> dict[str, float]:
        """Return end-effector position (m) and signed gripper pitch/roll (deg)."""
        q = np.asarray(q_deg, dtype=np.float64)
        T = self.forward_kinematics(q)
        pos = T[:3, 3]
        return {
            "x": float(pos[0]),
            "y": float(pos[1]),
            "z": float(pos[2]),
            "pitch_deg": self.signed_pitch_deg(q),
            "roll_deg": float(q[4]),
        }

    def clamp_joints(self, q_deg: np.ndarray) -> np.ndarray:
        return np.clip(np.asarray(q_deg, dtype=np.float64), self.lower_deg, self.upper_deg)

    def solve_ik_detailed(
        self,
        q_init_deg: np.ndarray,
        target_xyz: np.ndarray,
        target_pitch_deg: float | None = None,
        target_roll_deg: float | None = None,
        max_iters: int = 35,
        pos_tol_m: float = 1e-4,
        pitch_tol_deg: float = 0.25,
        accept_pos_m: float = 3e-3,
        accept_pitch_deg: float = 2.0,
        damping: float = 1e-2,
        pitch_weight: float = 0.08,
    ) -> IKResult:
        """Solve 4-DOF position + signed pitch IK with analytical Jacobian and active-set limits."""
        q = self.clamp_joints(np.asarray(q_init_deg, dtype=np.float64).copy())
        if target_roll_deg is not None:
            q[4] = float(np.clip(target_roll_deg, self.lower_deg[4], self.upper_deg[4]))

        tgt_pos = np.asarray(target_xyz, dtype=np.float64)
        lo = self.lower_deg[:4]
        hi = self.upper_deg[:4]
        pitch_row = np.array([0.0, -pitch_weight, -pitch_weight, -pitch_weight], dtype=np.float64)
        lim_eps = 1e-3

        prev_cost = float("inf")
        stall_count = 0

        for _ in range(max_iters):
            cur_pos, J_pos = self._fk_and_pos_jacobian(q)
            err_pos = tgt_pos - cur_pos
            pos_norm = float(np.linalg.norm(err_pos))

            if target_pitch_deg is not None:
                cur_pitch = self.signed_pitch_deg(q)
                err_pitch_deg = target_pitch_deg - cur_pitch
                if pos_norm < pos_tol_m and abs(err_pitch_deg) < pitch_tol_deg:
                    break
                err = np.array([err_pos[0], err_pos[1], err_pos[2], pitch_weight * math.radians(err_pitch_deg)])
                J = np.vstack((J_pos, pitch_row))
                m = 4
            else:
                if pos_norm < pos_tol_m:
                    break
                err = err_pos
                J = J_pos
                m = 3

            # Active-set DLS: if a joint is at a bound and wants to move further into it, mask it out
            free = np.ones(4, dtype=bool)
            dq_deg = np.zeros(4, dtype=np.float64)
            for _active_pass in range(4):
                if not np.any(free):
                    dq_deg[:] = 0.0
                    break
                J_f = J[:, free]
                A = J_f @ J_f.T + (damping**2) * np.eye(m, dtype=np.float64)
                dq_f = np.rad2deg(J_f.T @ np.linalg.solve(A, err))
                dq_deg[:] = 0.0
                dq_deg[free] = dq_f

                newly_blocked = (
                    (free & (q[:4] <= lo + lim_eps) & (dq_deg < 0.0))
                    | (free & (q[:4] >= hi - lim_eps) & (dq_deg > 0.0))
                )
                if not np.any(newly_blocked):
                    break
                free &= ~newly_blocked

            max_step = 15.0
            scale = float(np.max(np.abs(dq_deg)))
            if scale < 1e-4:
                break
            if scale > max_step:
                dq_deg *= max_step / scale

            q_next = np.clip(q[:4] + dq_deg, lo, hi)
            if float(np.max(np.abs(q_next - q[:4]))) < 1e-4:
                break
            q[:4] = q_next

            cost = float(np.dot(err, err))
            if prev_cost - cost < 1e-10:
                stall_count += 1
                if stall_count >= 3:
                    break
            else:
                stall_count = 0
            prev_cost = cost

        final_pos, _ = self._fk_and_pos_jacobian(q)
        pos_err = float(np.linalg.norm(tgt_pos - final_pos))
        pitch_err = (
            abs(target_pitch_deg - self.signed_pitch_deg(q)) if target_pitch_deg is not None else 0.0
        )
        converged = pos_err <= accept_pos_m and (
            target_pitch_deg is None or pitch_err <= accept_pitch_deg
        )
        saturated = tuple(
            ARM_JOINTS[j]
            for j in range(4)
            if q[j] <= lo[j] + 0.5 or q[j] >= hi[j] - 0.5
        )
        return IKResult(
            q_deg=q,
            converged=converged,
            pos_err_m=pos_err,
            pitch_err_deg=pitch_err,
            saturated_joints=saturated,
        )

    def solve_ik(
        self,
        q_init_deg: np.ndarray,
        target_xyz: np.ndarray,
        target_pitch_deg: float | None = None,
        target_roll_deg: float | None = None,
        **kwargs,
    ) -> tuple[np.ndarray, bool, float]:
        """Backwards-compatible tuple wrapper around solve_ik_detailed."""
        res = self.solve_ik_detailed(
            q_init_deg=q_init_deg,
            target_xyz=target_xyz,
            target_pitch_deg=target_pitch_deg,
            target_roll_deg=target_roll_deg,
            **kwargs,
        )
        return res.q_deg, res.converged, res.pos_err_m
