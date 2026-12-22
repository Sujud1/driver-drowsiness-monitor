"""Per-frame analysis: frame -> face -> landmarks -> signals -> driver state.

:class:`FrameAnalyzer` is the one object the live loop, the offline runner and
the benchmark share. The vision part (:meth:`FrameAnalyzer.process`) is kept
separate from the logic part (:meth:`FrameAnalyzer.process_landmarks`), so the
logic can be tested with synthetic landmarks and no camera or model files.
"""

from __future__ import annotations

import math
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from .config import Config
from .detect import Face, largest_face
from .eyes import BlinkDetector, EarBaseline, Event, Perclos, ear_from_landmarks
from .headpose import HeadPoseEstimator, Pose, PoseCalibrator
from .mouth import YawnDetector, mouth_aspect_ratio
from .state import DriverState, DriverStateMachine, Signals

NAN = float("nan")


@dataclass
class FrameResult:
    t: float
    face: bool
    box: tuple[float, float, float, float] | None = None
    landmarks: np.ndarray | None = None
    ear: float = NAN            # smoothed EAR used for closure (both eyes combined, see eyes.combine)
    ear_raw: float = NAN
    ear_right: float = NAN      # per-eye EAR (image-left eye = subject's right)
    ear_left: float = NAN
    ear_close_thr: float = NAN  # current (adaptive) closed threshold
    eyes_closed: bool = False
    mar: float = NAN
    yaw: float = NAN            # calibrated (neutral pose removed)
    pitch: float = NAN
    roll: float = NAN
    perclos: float = 0.0
    blinks: int = 0
    yawns: int = 0
    looking_away: bool = False
    calibrated: bool = False
    state: DriverState = DriverState.ALERT
    reasons: list[str] = field(default_factory=list)
    events: list[Event] = field(default_factory=list)  # events that ended on this frame
    timings: dict[str, float] = field(default_factory=dict)  # ms per stage


class IntervalTracker:
    """Tracks how long a boolean condition has held and logs it as events.

    ``active`` may be ``None`` (unknown, e.g. the face was lost mid-turn): that
    neither extends nor ends the interval. The interval ends once the
    condition has been false/unknown for more than ``max_gap`` seconds; its end
    time is the last time it was active.
    """

    def __init__(self, name: str, min_event: float = 0.5, max_gap: float = 0.0):
        self.name, self.min_event, self.max_gap = name, min_event, max_gap
        self._start: float | None = None
        self._last = 0.0
        self._peak = 0.0

    def active_for(self, t: float) -> float:
        if self._start is None or t - self._last > self.max_gap:
            return 0.0
        return t - self._start

    def update(self, t: float, active: bool | None, value: float = 0.0) -> Event | None:
        if active:
            if self._start is not None and t - self._last > self.max_gap:
                ev = self._end()
                self._start, self._last, self._peak = t, t, value
                return ev
            if self._start is None:
                self._start, self._peak = t, value
            self._last = t
            self._peak = max(self._peak, value)
            return None
        if self._start is not None and t - self._last > self.max_gap:
            return self._end()
        return None

    def _end(self) -> Event | None:
        start, self._start = self._start, None
        return Event(self.name, start, self._last, self._peak) if self._last - start >= self.min_event else None

    def flush(self, t: float) -> Event | None:
        return self._end() if self._start is not None else None


def _iou(a, b) -> float:
    ax1, ay1, bx1, by1 = a[0] + a[2], a[1] + a[3], b[0] + b[2], b[1] + b[3]
    iw = max(0.0, min(ax1, bx1) - max(a[0], b[0]))
    ih = max(0.0, min(ay1, by1) - max(a[1], b[1]))
    inter = iw * ih
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0.0


class FrameAnalyzer:
    def __init__(self, cfg: Config | None = None, *, detector: Callable | None = None,
                 landmarker: Callable | None = None, pose_estimator: Callable | None = None):
        self.cfg = cfg or Config()
        self._detector = detector
        self._landmarker = landmarker
        self.pose_estimator = pose_estimator or HeadPoseEstimator()
        c = self.cfg
        if c.eyes.combine not in ("max", "mean"):
            raise ValueError(f"eyes.combine must be 'max' or 'mean', not {c.eyes.combine!r}")
        self.baseline = EarBaseline(c.eyes.baseline_window, c.eyes.baseline_percentile, c.eyes.baseline_warmup,
                                    default=c.eyes.close_threshold / c.eyes.close_ratio)
        self.blink = BlinkDetector(c.eyes.close_threshold, c.eyes.open_threshold, c.eyes.min_blink, c.eyes.max_blink)
        self.perclos = Perclos(c.perclos.window)
        self.yawn = YawnDetector(c.mouth.open_threshold, c.mouth.close_threshold, c.mouth.min_yawn)
        self.calibrator = PoseCalibrator(c.headpose.calibrate_seconds, enabled=c.headpose.calibrate_seconds > 0)
        if c.headpose.method not in ("auto", "pnp"):
            raise ValueError(f"headpose.method must be 'auto' or 'pnp', not {c.headpose.method!r}")
        self.look_away = IntervalTracker("look_away", c.headpose.min_event, c.headpose.max_gap)
        self.no_face = IntervalTracker("no_face", c.headpose.min_event, c.headpose.max_gap)
        self.sm = DriverStateMachine(c.state, c.perclos)
        self._ears: deque[float] = deque(maxlen=max(1, c.eyes.smoothing_frames))
        self._box: tuple[float, float, float, float] | None = None
        self._last_face_t: float | None = None

    # -- lazy model loading so pure-logic use needs no model files ----------
    @property
    def detector(self):
        if self._detector is None:
            from .detect import YuNetDetector
            self._detector = YuNetDetector(score_thr=self.cfg.detector.score_threshold,
                                           max_side=self.cfg.detector.max_side)
        return self._detector

    @property
    def landmarker(self):
        if self._landmarker is None:
            from .landmarks import make_landmarker
            lc = self.cfg.landmarks
            self._landmarker = make_landmarker(lc.backend, margin=lc.crop_margin, crop_size=lc.crop_size,
                                               box_scale=lc.box_scale, box_shift_y=lc.box_shift_y)
        return self._landmarker

    def _smooth_box(self, box):
        a = self.cfg.landmarks.box_smoothing
        if self._box is None or a >= 1.0 or _iou(self._box, box) < 0.3:
            self._box = tuple(box)
        else:
            self._box = tuple(a * n + (1 - a) * o for n, o in zip(box, self._box))
        return self._box

    def process(self, frame: np.ndarray, t: float) -> FrameResult:
        """Full pipeline on one BGR frame taken at time ``t`` (seconds)."""
        t0 = time.perf_counter()
        face = largest_face(self.detector(frame))
        t1 = time.perf_counter()
        pts, box, pose = None, None, None
        if face is not None:
            box = self._smooth_box(face.box)
            pts = self.landmarker(frame, Face(box, face.score, face.kps))
            if pts is not None and self.cfg.headpose.method == "auto":
                pose = getattr(self.landmarker, "last_pose", None)
        t2 = time.perf_counter()
        res = self.process_landmarks(t, pts, frame.shape, box, pose=pose)
        t3 = time.perf_counter()
        res.timings = {"detect": (t1 - t0) * 1e3, "landmarks": (t2 - t1) * 1e3, "logic": (t3 - t2) * 1e3}
        return res

    def process_landmarks(self, t: float, pts: np.ndarray | None, img_shape: tuple[int, ...],
                          box: tuple[float, float, float, float] | None = None,
                          pose: Pose | None = None) -> FrameResult:
        """Logic part: update all detectors and the state machine from landmarks (or None).

        ``pose`` is a head pose already provided by the landmark model; if None
        it is estimated from the landmarks with the pose estimator (solvePnP).
        """
        c = self.cfg
        res = FrameResult(t=t, face=pts is not None, box=box, landmarks=pts)
        events: list[Event] = []

        def add(ev):
            if ev is not None:
                events.append(ev)

        if pts is None:
            self._box = None
            self.pose_estimator_reset()
            add(self.blink.update(t, NAN))
            add(self.yawn.update(t, NAN))
            add(self.look_away.update(t, None))  # unknown: a face lost mid-turn does not end the look-away
            add(self.no_face.update(t, True))
            self.perclos.update(t, None)
            if self._last_face_t is None:
                self._last_face_t = t
            res.ear_close_thr = self.blink.close_thr
        else:
            self._last_face_t = None
            add(self.no_face.update(t, False))
            mean, res.ear_right, res.ear_left = ear_from_landmarks(pts)
            ear = max(res.ear_right, res.ear_left) if c.eyes.combine == "max" else mean
            res.ear_raw = ear
            if not math.isnan(ear):
                self._ears.append(ear)
            res.ear = float(np.median(self._ears)) if self._ears else NAN
            if c.eyes.adaptive:
                base = self.baseline.update(t, res.ear)
                self.blink.set_thresholds(c.eyes.close_ratio * base, c.eyes.open_ratio * base)
            else:
                base = c.eyes.close_threshold / c.eyes.close_ratio
            res.ear_close_thr = self.blink.close_thr
            add(self.blink.update(t, res.ear))
            res.eyes_closed = self.blink.closed
            res.mar = mouth_aspect_ratio(pts)
            add(self.yawn.update(t, res.mar))
            raw = pose if pose is not None else self.pose_estimator(pts, img_shape)
            pose = self.calibrator.update(t, raw)
            if pose is not None:
                res.yaw, res.pitch, res.roll = pose.yaw, pose.pitch, pose.roll
            res.looking_away = self._is_looking_away(pose) and self.calibrator.calibrated
            add(self.look_away.update(t, res.looking_away, abs(res.yaw) if pose else 0.0))
            # PERCLOS uses a stricter closure than blinks (P80-style: eyelid mostly shut), so narrowed
            # eyes while talking or squinting do not add up to a drowsiness alarm.
            self.perclos.update(t, None if math.isnan(res.ear) else res.ear < c.perclos.closed_ratio * base)

        res.calibrated = self.calibrator.calibrated
        res.perclos = self.perclos.value(t)
        res.blinks = self.blink.blinks
        res.yawns = len(self.yawn.yawns)
        sig = Signals(
            t=t, face=res.face,
            eyes_closed_for=self.blink.closed_for(t),
            perclos=res.perclos, perclos_observed=self.perclos.observed,
            recent_yawns=self.yawn.count_since(t - c.state.yawn_window),
            looking_away_for=self.look_away.active_for(t),
            no_face_for=self.no_face.active_for(t),
        )
        d = self.sm.update(sig)
        res.state, res.reasons, res.events = d.state, d.reasons, events
        return res

    def pose_estimator_reset(self) -> None:
        if hasattr(self.pose_estimator, "reset"):
            self.pose_estimator.reset()

    def _is_looking_away(self, pose: Pose | None) -> bool:
        if pose is None:
            return False
        h = self.cfg.headpose
        return abs(pose.yaw) > h.yaw_limit or pose.pitch < -h.pitch_down_limit or pose.pitch > h.pitch_up_limit

    def finish(self, t: float) -> list[Event]:
        """Close events still open at the end of a video."""
        evs = [self.blink.flush(t), self.yawn.flush(t), self.look_away.flush(t), self.no_face.flush(t)]
        return [e for e in evs if e is not None]
