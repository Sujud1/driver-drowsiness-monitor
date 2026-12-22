r"""Eye state: eye aspect ratio (EAR), blinks, long eye closures and PERCLOS.

EAR (Soukupová & Čech, 2016) for one eye with landmarks p1..p6 (iBUG order,
p1/p4 = corners, p2/p3 = upper lid, p5/p6 = lower lid)::

    EAR = (|p2 - p6| + |p3 - p5|) / (2 * |p1 - p4|)

It is roughly constant (~0.25-0.35) while the eye is open and drops towards 0
when it closes. Everything here is time-based (seconds, not frames) so the
logic behaves the same at 10 FPS and at 30 FPS.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

import numpy as np

from .landmarks import LEFT_EYE, RIGHT_EYE


def eye_aspect_ratio(eye: np.ndarray) -> float:
    """EAR of one eye given its 6 landmarks as a (6, 2) array."""
    eye = np.asarray(eye, dtype=np.float64)
    if eye.shape != (6, 2):
        raise ValueError(f"expected (6, 2) eye landmarks, got {eye.shape}")
    p1, p2, p3, p4, p5, p6 = eye
    horiz = np.linalg.norm(p1 - p4)
    if horiz < 1e-9:
        return float("nan")
    return float((np.linalg.norm(p2 - p6) + np.linalg.norm(p3 - p5)) / (2.0 * horiz))


def ear_from_landmarks(pts: np.ndarray) -> tuple[float, float, float]:
    """(mean EAR, right-eye EAR, left-eye EAR) from 68 landmarks."""
    r = eye_aspect_ratio(pts[RIGHT_EYE])
    l = eye_aspect_ratio(pts[LEFT_EYE])
    return (r + l) / 2.0, r, l


@dataclass
class Event:
    """A detected event with start/end time in seconds."""

    type: str  # "blink" | "eyes_closed" | "yawn" | "look_away" | "no_face"
    start: float
    end: float
    peak: float = float("nan")  # e.g. min EAR, max MAR, max |yaw|

    @property
    def duration(self) -> float:
        return self.end - self.start


class EarBaseline:
    """Per-person open-eye EAR, so thresholds adapt to different eye shapes.

    Keeps EAR samples from the last ``window`` seconds and reports a high
    percentile (eyes are open most of the time). Until ``warmup`` seconds of
    data exist it returns ``default``.
    """

    def __init__(self, window: float = 30.0, percentile: float = 80.0, warmup: float = 3.0, default: float = 0.30):
        self.window, self.percentile, self.warmup, self.default = window, percentile, warmup, default
        self._buf: deque[tuple[float, float]] = deque()

    def update(self, t: float, ear: float) -> float:
        if not math.isnan(ear):
            self._buf.append((t, ear))
        while self._buf and self._buf[0][0] < t - self.window:
            self._buf.popleft()
        return self.value

    @property
    def value(self) -> float:
        if len(self._buf) < 2 or self._buf[-1][0] - self._buf[0][0] < self.warmup:
            return self.default
        return float(np.percentile([e for _, e in self._buf], self.percentile))


class BlinkDetector:
    """Turns an EAR time series into blink and long-closure events.

    The eye counts as closed when EAR < ``close_thr`` and open again when
    EAR > ``open_thr`` (hysteresis, so noise around one threshold does not
    produce double blinks). A closure lasting ``min_blink``..``max_blink``
    seconds is a ``blink``; longer is ``eyes_closed`` (a possible microsleep).
    Missing samples (NaN, e.g. no face) for longer than ``max_gap`` seconds
    cancel an ongoing closure.
    """

    def __init__(self, close_thr: float = 0.20, open_thr: float = 0.23, min_blink: float = 0.04,
                 max_blink: float = 0.5, max_gap: float = 0.5):
        if open_thr < close_thr:
            raise ValueError("open_thr must be >= close_thr")
        self.close_thr, self.open_thr = close_thr, open_thr
        self.min_blink, self.max_blink, self.max_gap = min_blink, max_blink, max_gap
        self.closed = False
        self._start: float | None = None
        self._last_t: float | None = None
        self._min_ear = float("inf")
        self.blinks = 0

    def set_thresholds(self, close_thr: float, open_thr: float) -> None:
        self.close_thr, self.open_thr = close_thr, max(open_thr, close_thr)

    def closed_for(self, t: float) -> float:
        """Seconds the eyes have currently been closed (0 if open)."""
        return t - self._start if self.closed and self._start is not None else 0.0

    def update(self, t: float, ear: float) -> Event | None:
        if math.isnan(ear):
            if self.closed and self._last_t is not None and t - self._last_t > self.max_gap:
                self.closed, self._start = False, None
            return None
        self._last_t = t
        if not self.closed:
            if ear < self.close_thr:
                self.closed, self._start, self._min_ear = True, t, ear
            return None
        self._min_ear = min(self._min_ear, ear)
        if ear > self.open_thr:
            start, self.closed, self._start = self._start, False, None
            dur = t - start
            if dur < self.min_blink:
                return None
            if dur <= self.max_blink:
                self.blinks += 1
                return Event("blink", start, t, self._min_ear)
            return Event("eyes_closed", start, t, self._min_ear)
        return None

    def flush(self, t: float) -> Event | None:
        """Close an event still open at the end of a video."""
        if not self.closed or self._start is None:
            return None
        start, self.closed, self._start = self._start, False, None
        dur = t - start
        if dur < self.min_blink:
            return None
        if dur <= self.max_blink:
            self.blinks += 1
            return Event("blink", start, t, self._min_ear)
        return Event("eyes_closed", start, t, self._min_ear)


class Perclos:
    """PERCLOS: fraction of time the eyes were closed over a sliding window.

    Each sample ``(t, closed)`` holds until the next sample; holds longer than
    ``max_dt`` (dropped frames, no face) are capped so gaps do not count. The
    result is the closed time divided by the observed time in the last
    ``window`` seconds (default 60 s, the usual PERCLOS definition).
    """

    def __init__(self, window: float = 60.0, max_dt: float = 0.5):
        self.window, self.max_dt = window, max_dt
        self._samples: deque[tuple[float, bool]] = deque()

    def update(self, t: float, closed: bool | None) -> float:
        """Add a sample (``None`` = unknown) and return the current PERCLOS."""
        if closed is not None:
            self._samples.append((t, bool(closed)))
        while len(self._samples) > 1 and self._samples[1][0] <= t - self.window:
            self._samples.popleft()
        return self.value(t)

    def value(self, t: float) -> float:
        s = list(self._samples)
        if len(s) < 2:
            return 0.0
        lo = t - self.window
        closed = total = 0.0
        for (t0, c), (t1, _) in zip(s, s[1:] + [(t, False)]):
            a, b = max(t0, lo), min(t1, t0 + self.max_dt)
            if b <= a:
                continue
            total += b - a
            if c:
                closed += b - a
        return closed / total if total > 0 else 0.0

    @property
    def observed(self) -> float:
        """Seconds of history currently held (useful to know when PERCLOS is meaningful)."""
        return self._samples[-1][0] - self._samples[0][0] if len(self._samples) > 1 else 0.0
