"""Synthetic 68-point faces (iBUG layout) with controllable eye and mouth opening.

Not anatomically exact — just geometrically consistent, so EAR/MAR come out
as requested and indices match the real landmark model.
"""

from __future__ import annotations

import numpy as np


def eye(cx: float, cy: float, width: float, ear: float) -> np.ndarray:
    """6 eye points (p1..p6) whose EAR is exactly ``ear``."""
    # p2/p3 at -h/2 and p5/p6 at +h/2 -> both vertical distances = h -> EAR = 2h / (2w) = h / w
    h = ear * width
    return np.array([
        [cx - width / 2, cy],
        [cx - width / 6, cy - h / 2],
        [cx + width / 6, cy - h / 2],
        [cx + width / 2, cy],
        [cx + width / 6, cy + h / 2],
        [cx - width / 6, cy + h / 2],
    ])


def mouth_inner(cx: float, cy: float, width: float, mar: float) -> np.ndarray:
    """8 inner-lip points (60..67) whose MAR (see ddm.mouth) is exactly ``mar``."""
    h = mar * width
    return np.array([
        [cx - width / 2, cy],            # 60 left corner
        [cx - width / 4, cy - h / 2],    # 61
        [cx, cy - h / 2],                # 62
        [cx + width / 4, cy - h / 2],    # 63
        [cx + width / 2, cy],            # 64 right corner
        [cx + width / 4, cy + h / 2],    # 65
        [cx, cy + h / 2],                # 66
        [cx - width / 4, cy + h / 2],    # 67
    ])


def face68(ear: float = 0.3, mar: float = 0.05, scale: float = 100.0, cx: float = 320.0, cy: float = 240.0,
           ear_left: float | None = None) -> np.ndarray:
    s = scale
    pts = np.zeros((68, 2))
    a = np.linspace(np.pi * 0.95, np.pi * 0.05, 17)
    pts[0:17] = np.c_[cx + 0.9 * s * np.cos(a), cy + 0.1 * s + 0.9 * s * np.sin(a)]   # jaw
    pts[17:22] = np.c_[np.linspace(cx - 0.75 * s, cx - 0.15 * s, 5), np.full(5, cy - 0.55 * s)]
    pts[22:27] = np.c_[np.linspace(cx + 0.15 * s, cx + 0.75 * s, 5), np.full(5, cy - 0.55 * s)]
    pts[27:31] = np.c_[np.full(4, cx), np.linspace(cy - 0.35 * s, cy + 0.1 * s, 4)]   # nose bridge
    pts[31:36] = np.c_[np.linspace(cx - 0.2 * s, cx + 0.2 * s, 5), np.full(5, cy + 0.2 * s)]
    pts[36:42] = eye(cx - 0.42 * s, cy - 0.3 * s, 0.3 * s, ear)
    pts[42:48] = eye(cx + 0.42 * s, cy - 0.3 * s, 0.3 * s, ear if ear_left is None else ear_left)
    outer = mouth_inner(cx, cy + 0.5 * s, 0.6 * s, mar + 0.3)
    pts[48:60] = np.vstack([outer, outer[[1, 3, 5, 7]]])   # rough outer lip (12 points)
    pts[60:68] = mouth_inner(cx, cy + 0.5 * s, 0.45 * s, mar)
    return pts
