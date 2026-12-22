"""On-screen overlay: state banner, landmarks and live metrics."""

from __future__ import annotations

import numpy as np

from ._cv import cv2 as _cv2
from .landmarks import INNER_MOUTH, LEFT_EYE, RIGHT_EYE
from .pipeline import FrameResult
from .state import DriverState

# BGR versions of the report's status colours (good / serious / critical)
COLORS = {
    DriverState.ALERT: (35, 172, 10),
    DriverState.DISTRACTED: (89, 138, 241),
    DriverState.DROWSY: (61, 60, 220),
}
WHITE, GREY, CYAN = (255, 255, 255), (170, 170, 170), (230, 216, 0)


def _poly(img, pts, color, closed=True, t=1):
    cv2 = _cv2()
    cv2.polylines(img, [np.round(pts).astype(np.int32)], closed, color, t, cv2.LINE_AA)


def metric_lines(r: FrameResult, fps: float | None = None) -> list[str]:
    def f(v, fmt):
        return "--" if v != v else format(v, fmt)  # NaN check

    lines = [
        f"EAR   {f(r.ear, '.3f')}  (closed < {f(r.ear_close_thr, '.3f')})",
        f"MAR   {f(r.mar, '.2f')}",
        f"PERCLOS {r.perclos:5.1%}",
        f"yaw {f(r.yaw, '+5.0f')}  pitch {f(r.pitch, '+5.0f')}",
        f"blinks {r.blinks}  yawns {r.yawns}",
    ]
    if fps:
        lines.append(f"{fps:4.1f} FPS")
    if not r.calibrated and r.face:
        lines.append("calibrating head pose...")
    return lines


def draw_overlay(frame: np.ndarray, r: FrameResult, fps: float | None = None,
                 show_landmarks: bool = True) -> np.ndarray:
    """Draw on ``frame`` in place and return it."""
    cv2 = _cv2()
    h, w = frame.shape[:2]
    s = max(0.5, w / 1280)  # text scale
    color = COLORS[r.state]
    th = max(1, round(2 * s))

    if r.box is not None:
        x, y, bw, bh = (int(v) for v in r.box)
        cv2.rectangle(frame, (x, y), (x + bw, y + bh), color, th)
    if show_landmarks and r.landmarks is not None:
        p = r.landmarks
        eye_col = (0, 0, 255) if r.eyes_closed else CYAN
        _poly(frame, p[RIGHT_EYE], eye_col, t=th)
        _poly(frame, p[LEFT_EYE], eye_col, t=th)
        _poly(frame, p[INNER_MOUTH], CYAN, t=th)
        for (a, b) in p.astype(int):
            cv2.circle(frame, (a, b), max(1, th - 1), GREY, -1, cv2.LINE_AA)

    # banner
    bh = int(48 * s)
    cv2.rectangle(frame, (0, 0), (w, bh), color, -1)
    label = r.state.value + ("  -  " + ", ".join(r.reasons) if r.reasons else "")
    cv2.putText(frame, label, (int(12 * s), int(34 * s)), cv2.FONT_HERSHEY_SIMPLEX, 0.9 * s, WHITE,
                max(1, round(2 * s)), cv2.LINE_AA)

    # metrics panel
    lines = metric_lines(r, fps)
    lh = int(26 * s)
    x0, y0 = int(10 * s), bh + int(10 * s)
    panel_w = int(330 * s)
    sub = frame[y0:y0 + lh * len(lines) + int(10 * s), x0:x0 + panel_w]
    if sub.size:
        sub[:] = (sub * 0.45).astype(frame.dtype)
    for i, line in enumerate(lines):
        cv2.putText(frame, line, (x0 + int(8 * s), y0 + lh * (i + 1) - int(4 * s)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6 * s, WHITE, max(1, round(1.2 * s)), cv2.LINE_AA)
    return frame
