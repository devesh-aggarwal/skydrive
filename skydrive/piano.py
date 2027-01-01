"""Piano keyboard geometry, 2-key calibration (C4 & C5), and note-to-3D-pose mapping."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

# v2 slim single-note piano finger tip offset in gripper_frame_link (meters)
PIANO_V2_TOOL_OFFSET_M: tuple[float, float, float] = (-0.0079, 0.0, 0.0696)

# Wrist roll offset (deg) so the 6.5mm slim finger stays square to piano keys:
# wrist_roll = shoulder_pan + PIANO_WRIST_ROLL_OFFSET_DEG
PIANO_WRIST_ROLL_OFFSET_DEG: float = 2.8

# Physical vertical pitch in URDF convention for v2 piano finger (-85 deg = dead vertical)
PIANO_VERTICAL_PITCH_DEG: float = -85.0

# White-key fractional positions along the octave from C (0.0) to next C (7.0).
# Black keys sit between their adjacent white keys and further back (+X) & higher (+Z).
_NOTE_OFFSETS: dict[str, tuple[float, bool]] = {
    "C": (0.0, False),
    "C#": (0.55, True),
    "DB": (0.55, True),
    "D": (1.0, False),
    "D#": (1.45, True),
    "EB": (1.45, True),
    "E": (2.0, False),
    "F": (3.0, False),
    "F#": (3.55, True),
    "GB": (3.55, True),
    "G": (4.0, False),
    "G#": (4.50, True),
    "AB": (4.50, True),
    "A": (5.0, False),
    "A#": (5.45, True),
    "BB": (5.45, True),
    "B": (6.0, False),
}

# Default playable keyboard range shown in the UI
UI_NOTES: tuple[str, ...] = (
    "C4", "C#4", "D4", "D#4", "E4", "F4", "F#4", "G4", "G#4", "A4", "A#4", "B4", "C5",
)


def parse_note_name(note: str) -> tuple[float, bool] | None:
    """Parse e.g. 'C4', 'F#4', 'Bb4' -> (white_key_index_from_C4, is_black)."""
    s = note.strip().upper()
    if len(s) < 2:
        return None
    if not s[-1].isdigit():
        return None
    octave = int(s[-1])
    name = s[:-1]
    if name not in _NOTE_OFFSETS:
        return None
    frac, is_black = _NOTE_OFFSETS[name]
    return (octave - 4) * 7.0 + frac, is_black


@dataclass
class PianoCalibration:
    """2-key piano calibration from hover poses above C4 and C5 (in base_link meters)."""

    c4_xyz: np.ndarray | None = None
    c5_xyz: np.ndarray | None = None
    black_back_m: float = 0.036    # +X shift toward black keys (m)
    black_up_m: float = 0.000      # hover at SAME safe height above ALL keys (never clip black keys!)
    white_depth_m: float = 0.036   # vertical downward travel from safe hover to bottom of white key (m)
    black_depth_m: float = 0.024   # vertical downward travel from safe hover to bottom of black key (m)

    @property
    def is_calibrated(self) -> bool:
        if self.c4_xyz is None or self.c5_xyz is None:
            return False
        if not (np.all(np.isfinite(self.c4_xyz)) and np.all(np.isfinite(self.c5_xyz))):
            return False
        horiz_dist = float(np.linalg.norm(self.c5_xyz[:2] - self.c4_xyz[:2]))
        z_diff = abs(float(self.c5_xyz[2] - self.c4_xyz[2]))
        return 0.10 <= horiz_dist <= 0.22 and z_diff <= 0.030

    def hover_plane_z(self, x: float, y: float) -> float | None:
        """Interpolated safe hover Z along the calibrated C4-C5 keyboard line."""
        if not self.is_calibrated or self.c4_xyz is None or self.c5_xyz is None:
            return None
        v = self.c5_xyz - self.c4_xyz
        denom = float(np.dot(v[:2], v[:2]))
        if denom < 1e-8:
            return float(self.c4_xyz[2])
        t = float(np.dot(np.array([x, y], dtype=np.float64) - self.c4_xyz[:2], v[:2]) / denom)
        t = float(np.clip(t, 0.0, 1.0))
        return float(self.c4_xyz[2] + t * v[2])

    def note_hover_xyz(self, note: str) -> np.ndarray | None:
        """Return 3D hover position (m) for the given note (e.g. 'E4', 'F#4')."""
        if not self.is_calibrated or self.c4_xyz is None or self.c5_xyz is None:
            return None
        parsed = parse_note_name(note)
        if parsed is None:
            return None
        idx_from_c4, is_black = parsed
        # Restrict to calibrated C4..C5 octave (0..7 white keys) so extrapolation never overshoots workspace
        if idx_from_c4 < -0.5 or idx_from_c4 > 7.5:
            return None
        vec = self.c5_xyz - self.c4_xyz
        # t = 0 at C4, t = 1 at C5 (7 white keys)
        t = idx_from_c4 / 7.0
        pos = self.c4_xyz + t * vec
        if is_black:
            # Perpendicular horizontal unit vector pointing away from robot base (+X direction)
            horiz = np.array([vec[0], vec[1]], dtype=np.float64)
            hnorm = float(np.linalg.norm(horiz))
            if hnorm > 1e-6:
                u_right = horiz / hnorm
                # Rotate 90 deg in XY plane, pick the side with positive X (toward piano fallboard)
                cand = np.array([-u_right[1], u_right[0]], dtype=np.float64)
                if cand[0] < 0.0:
                    cand = -cand
                pos = pos + np.array([cand[0] * self.black_back_m, cand[1] * self.black_back_m, self.black_up_m])
            else:
                pos = pos + np.array([self.black_back_m, 0.0, self.black_up_m])
        return pos

    def note_is_black(self, note: str) -> bool:
        parsed = parse_note_name(note)
        return bool(parsed and parsed[1])

    def strike_depth_for(self, key_type: str = "white") -> float:
        return self.black_depth_m if key_type == "black" else self.white_depth_m

    def to_dict(self) -> dict[str, Any]:
        return {
            "calibrated": self.is_calibrated,
            "c4_xyz": None if self.c4_xyz is None else [round(float(v), 5) for v in self.c4_xyz],
            "c5_xyz": None if self.c5_xyz is None else [round(float(v), 5) for v in self.c5_xyz],
            "white_depth_mm": round(self.white_depth_m * 1000.0, 1),
            "black_depth_mm": round(self.black_depth_m * 1000.0, 1),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> PianoCalibration:
        if not isinstance(data, dict):
            return cls()
        def _parse_vec(raw: Any) -> np.ndarray | None:
            if not isinstance(raw, list) or len(raw) != 3:
                return None
            try:
                arr = np.array([float(v) for v in raw], dtype=np.float64)
            except (TypeError, ValueError):
                return None
            return arr if np.all(np.isfinite(arr)) else None

        c4 = _parse_vec(data.get("c4_xyz"))
        c5 = _parse_vec(data.get("c5_xyz"))
        try:
            white_mm = float(data.get("white_depth_mm", data.get("strike_depth_mm", 36.0)))
        except (TypeError, ValueError):
            white_mm = 36.0
        try:
            black_mm = float(data.get("black_depth_mm", 24.0))
        except (TypeError, ValueError):
            black_mm = 24.0
        white_m = float(np.clip(white_mm / 1000.0, 0.010, 0.050))
        black_m = float(np.clip(black_mm / 1000.0, 0.008, min(0.040, white_m)))
        return cls(c4_xyz=c4, c5_xyz=c5, white_depth_m=white_m, black_depth_m=black_m)
