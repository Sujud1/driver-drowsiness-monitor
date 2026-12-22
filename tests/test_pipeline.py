import numpy as np
import pytest

from ddm.config import Config
from ddm.detect import Face
from ddm.headpose import Pose
from ddm.pipeline import FrameAnalyzer, IntervalTracker, _iou
from ddm.state import DriverState

from .synth import face68

SHAPE = (480, 640, 3)


class FakePose:
    """Pose estimator stub: returns whatever pose the test sets."""

    def __init__(self):
        self.pose = Pose(0.0, 0.0, 0.0)
        self.resets = 0

    def __call__(self, pts, shape):
        return self.pose

    def reset(self):
        self.resets += 1


def make(cfg=None):
    pose = FakePose()
    return FrameAnalyzer(cfg or Config(), pose_estimator=pose), pose


def feed(fa, n, fps=30.0, t0=0.0, pts_fn=lambda i: face68()):
    out = []
    for i in range(n):
        out.append(fa.process_landmarks(t0 + i / fps, pts_fn(i), SHAPE))
    return out


def test_alert_with_open_eyes():
    fa, _ = make()
    res = feed(fa, 100)
    assert res[-1].state == DriverState.ALERT
    assert res[-1].ear == pytest.approx(0.3)
    assert res[-1].calibrated


def test_blink_counted_and_not_drowsy():
    fa, _ = make()
    feed(fa, 150)  # 5 s of open eyes -> baseline learned
    res = feed(fa, 30, t0=5.0, pts_fn=lambda i: face68(ear=0.08 if 5 <= i < 11 else 0.3))
    evs = [e for r in res for e in r.events]
    assert [e.type for e in evs] == ["blink"]
    assert res[-1].blinks == 1
    assert all(r.state == DriverState.ALERT for r in res)


def test_long_eye_closure_makes_drowsy_then_recovers():
    fa, _ = make()
    feed(fa, 150)
    closed = feed(fa, 60, t0=5.0, pts_fn=lambda i: face68(ear=0.05))  # 2 s closed
    assert closed[-1].state == DriverState.DROWSY
    assert any("eyes closed" in r for r in closed[-1].reasons)
    opened = feed(fa, 90, t0=7.0)
    assert [e.type for r in opened for e in r.events] == ["eyes_closed"]
    assert opened[-1].state == DriverState.ALERT


def test_yawn_event():
    fa, _ = make()
    feed(fa, 30)
    res = feed(fa, 90, t0=1.0, pts_fn=lambda i: face68(mar=0.8 if i < 60 else 0.05))
    evs = [e for r in res for e in r.events]
    assert [e.type for e in evs] == ["yawn"] and res[-1].yawns == 1


def test_three_yawns_make_drowsy():
    fa, _ = make()
    t = 0.0
    for _ in range(3):
        feed(fa, 60, t0=t, pts_fn=lambda i: face68(mar=0.8))
        feed(fa, 30, t0=t + 2.0)
        t += 3.0
    assert fa.process_landmarks(t, face68(), SHAPE).state == DriverState.DROWSY


def test_looking_away_after_calibration():
    fa, pose = make()
    pose.pose = Pose(10.0, 5.0, 0.0)  # off-centre camera: neutral pose is (10, 5)
    feed(fa, 120)
    assert fa.calibrator.offset == pytest.approx((10.0, 5.0))
    pose.pose = Pose(50.0, 5.0, 0.0)  # 40 deg away from neutral
    res = feed(fa, 75, t0=4.0)
    assert res[-1].looking_away and res[-1].state == DriverState.DISTRACTED
    assert res[-1].yaw == pytest.approx(40.0)
    pose.pose = Pose(10.0, 5.0, 0.0)
    res = feed(fa, 60, t0=6.5)
    assert [e.type for r in res for e in r.events] == ["look_away"]
    assert res[-1].state == DriverState.ALERT


def test_looking_down_is_distraction():
    fa, pose = make()
    feed(fa, 100)
    pose.pose = Pose(0.0, -30.0, 0.0)
    assert feed(fa, 75, t0=4.0)[-1].state == DriverState.DISTRACTED


def test_no_face_distracted_and_event():
    fa, pose = make()
    feed(fa, 30)
    res = feed(fa, 75, t0=1.0, pts_fn=lambda i: None)
    assert not res[-1].face and res[-1].state == DriverState.DISTRACTED
    assert pose.resets > 0
    res = feed(fa, 3, t0=3.6)
    assert [e.type for r in res for e in r.events] == ["no_face"]


def test_fixed_thresholds_when_not_adaptive():
    cfg = Config()
    cfg.eyes.adaptive = False
    fa, _ = make(cfg)
    r = feed(fa, 10)[-1]
    assert r.ear_close_thr == pytest.approx(cfg.eyes.close_threshold)


def test_finish_flushes_open_events():
    fa, pose = make()
    feed(fa, 100)
    pose.pose = Pose(60.0, 0.0, 0.0)
    feed(fa, 60, t0=4.0, pts_fn=lambda i: face68(ear=0.05, mar=0.9))
    types = sorted(e.type for e in fa.finish(6.0))
    assert types == ["eyes_closed", "look_away", "yawn"]


def test_process_with_stub_models():
    pts = face68()

    def detector(img):
        return [Face((200, 100, 240, 280), 0.9), Face((0, 0, 20, 20), 0.95)]

    seen = {}

    def landmarker(img, face):
        seen["box"] = face.box
        return pts

    fa = FrameAnalyzer(detector=detector, landmarker=landmarker, pose_estimator=FakePose())
    res = fa.process(np.zeros(SHAPE, np.uint8), 0.0)
    assert res.face and seen["box"] == (200, 100, 240, 280)  # largest face used
    assert set(res.timings) == {"detect", "landmarks", "logic"}
    # box smoothing: a small move is averaged with the previous box
    fa._detector = lambda img: [Face((210, 100, 240, 280), 0.9)]
    fa.process(np.zeros(SHAPE, np.uint8), 0.033)
    assert seen["box"][0] == pytest.approx(205)
    # no face -> landmarker not called, box reset
    fa._detector = lambda img: []
    res = fa.process(np.zeros(SHAPE, np.uint8), 0.066)
    assert not res.face and fa._box is None


def test_interval_tracker():
    it = IntervalTracker("x", min_event=0.5)
    assert it.update(0.0, True, 3) is None and it.active_for(0.4) == pytest.approx(0.4)
    it.update(0.2, True, 7)
    ev = it.update(1.0, False)
    assert ev.type == "x" and ev.duration == 1.0 and ev.peak == 7
    it.update(2.0, True)
    assert it.update(2.2, False) is None  # too short
    assert it.flush(3.0) is None


def test_iou():
    assert _iou((0, 0, 10, 10), (0, 0, 10, 10)) == pytest.approx(1.0)
    assert _iou((0, 0, 10, 10), (20, 20, 5, 5)) == 0.0
    assert _iou((0, 0, 0, 0), (0, 0, 0, 0)) == 0.0
