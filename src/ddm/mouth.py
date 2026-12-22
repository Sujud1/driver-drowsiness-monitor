r"""Mouth opening (MAR) and yawn detection.

MAR on the 8 inner-lip landmarks (60..67, iBUG)::

    MAR = (|p61 - p67| + |p62 - p66| + |p63 - p65|) / (3 * |p60 - p64|)

Closed mouth ~0-0.1, talking briefly reaches ~0.3-0.5, a yawn stays wide
open (MAR well above 0.5) for a second or more. The minimum duration is what
separates yawns from speech.
"""

from __future__ import annotations

import math

import numpy as np

from .eyes import Event


def mouth_aspect_ratio(pts: np.ndarray) -> float:
    """MAR from 68 landmarks (uses the inner-lip points 60..67)."""
    p = np.asarray(pts, dtype=np.float64)
    if p.shape[0] < 68:
        raise ValueError(f"expected 68 landmarks, got {p.shape[0]}")
    width = np.linalg.norm(p[60] - p[64])
    if width < 1e-9:
        return float("nan")
    v = np.linalg.norm(p[61] - p[67]) + np.linalg.norm(p[62] - p[66]) + np.linalg.norm(p[63] - p[65])
    return float(v / (3.0 * width))


class YawnDetector:
    """A yawn = MAR above ``open_thr`` for at least ``min_dur`` seconds.

    The mouth counts as closed again when MAR drops below ``close_thr``
    (hysteresis). The event is emitted when the mouth closes; ``open_for``
    reports an ongoing opening so the state machine can react before that.
    """

    def __init__(self, open_thr: float = 0.5, close_thr: float = 0.4, min_dur: float = 1.5, max_gap: float = 0.5):
        if close_thr > open_thr:
            raise ValueError("close_thr must be <= open_thr")
        self.open_thr, self.close_thr, self.min_dur, self.max_gap = open_thr, close_thr, min_dur, max_gap
        self.open = False
        self._start: float | None = None
        self._last_t: float | None = None
        self._peak = 0.0
        self.yawns: list[float] = []  # end times of yawns (for "N yawns in the last M minutes")

    def open_for(self, t: float) -> float:
        return t - self._start if self.open and self._start is not None else 0.0

    def count_since(self, t0: float) -> int:
        return sum(1 for t in self.yawns if t >= t0)

    def _finish(self, t: float) -> Event | None:
        start, self.open, self._start = self._start, False, None
        if start is not None and t - start >= self.min_dur:
            self.yawns.append(t)
            return Event("yawn", start, t, self._peak)
        return None

    def update(self, t: float, mar: float) -> Event | None:
        if math.isnan(mar):
            if self.open and self._last_t is not None and t - self._last_t > self.max_gap:
                return self._finish(self._last_t)
            return None
        self._last_t = t
        if not self.open:
            if mar > self.open_thr:
                self.open, self._start, self._peak = True, t, mar
            return None
        self._peak = max(self._peak, mar)
        if mar < self.close_thr:
            return self._finish(t)
        return None

    def flush(self, t: float) -> Event | None:
        return self._finish(t) if self.open else None
