import math

import numpy as np
import pytest

from ddm.eyes import BlinkDetector, EarBaseline, Perclos, ear_from_landmarks, eye_aspect_ratio

from .synth import eye, face68


@pytest.mark.parametrize("ear", [0.0, 0.1, 0.25, 0.35])
def test_ear_synthetic_eye(ear):
    assert eye_aspect_ratio(eye(10, 20, 30, ear)) == pytest.approx(ear)


def test_ear_invariant_to_scale_and_rotation():
    e = eye(0, 0, 40, 0.3)
    th = np.deg2rad(25)
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    assert eye_aspect_ratio(3.5 * e @ R.T + 100) == pytest.approx(0.3)


def test_ear_bad_input():
    with pytest.raises(ValueError):
        eye_aspect_ratio(np.zeros((5, 2)))
    assert math.isnan(eye_aspect_ratio(np.zeros((6, 2))))


def test_ear_from_landmarks_both_eyes():
    mean, r, l = ear_from_landmarks(face68(ear=0.3, ear_left=0.1))
    assert r == pytest.approx(0.3) and l == pytest.approx(0.1) and mean == pytest.approx(0.2)


def run(det, series, fps=30.0):
    evs = []
    for i, e in enumerate(series):
        ev = det.update(i / fps, e)
        if ev:
            evs.append(ev)
    return evs


def test_blink_detected_once():
    series = [0.3] * 30 + [0.1] * 6 + [0.3] * 30  # 200 ms closure
    evs = run(BlinkDetector(), series)
    assert [e.type for e in evs] == ["blink"]
    assert evs[0].duration == pytest.approx(0.2)
    assert evs[0].peak == pytest.approx(0.1)


def test_hysteresis_suppresses_double_blink():
    # noise between close (0.20) and open (0.23) thresholds must not re-open the eye
    series = [0.3] * 10 + [0.1, 0.22, 0.1, 0.21, 0.1] + [0.3] * 10
    evs = run(BlinkDetector(), series)
    assert len(evs) == 1


def test_long_closure_is_eyes_closed():
    series = [0.3] * 10 + [0.05] * 45 + [0.3] * 10  # 1.5 s
    det = BlinkDetector()
    evs = run(det, series)
    assert [e.type for e in evs] == ["eyes_closed"] and det.blinks == 0
    assert evs[0].duration == pytest.approx(1.5)


def test_closed_for_and_flush():
    det = BlinkDetector()
    run(det, [0.3] * 5 + [0.05] * 60)
    t_end = 64 / 30
    assert det.closed_for(t_end) == pytest.approx(60 / 30 - 1 / 30, abs=0.05)
    ev = det.flush(t_end)
    assert ev and ev.type == "eyes_closed"
    assert det.closed_for(t_end) == 0.0


def test_flush_short_closure_is_blink():
    det = BlinkDetector()
    run(det, [0.3] * 5 + [0.05] * 6)
    ev = det.flush(11 / 30)
    assert ev and ev.type == "blink" and det.blinks == 1
    assert det.flush(1.0) is None


def test_too_short_closure_ignored():
    det = BlinkDetector(min_blink=0.1)
    assert run(det, [0.3] * 5 + [0.1] * 2 + [0.3] * 5) == []


def test_nan_gap_cancels_closure():
    det = BlinkDetector(max_gap=0.5)
    series = [0.3] * 5 + [0.1] * 3 + [float("nan")] * 30 + [0.3] * 5
    assert run(det, series) == []
    assert not det.closed


def test_threshold_validation_and_update():
    with pytest.raises(ValueError):
        BlinkDetector(close_thr=0.3, open_thr=0.2)
    d = BlinkDetector()
    d.set_thresholds(0.15, 0.1)
    assert d.open_thr == 0.15


def test_baseline_warmup_and_percentile():
    b = EarBaseline(window=10, warmup=2, default=0.3, percentile=80)
    assert b.update(0.0, 0.4) == 0.3  # warming up
    vals = [0.2] * 10 + [0.4] * 40
    for i, v in enumerate(vals):
        b.update(i * 0.1, v)
    assert b.value == pytest.approx(0.4)
    b.update(100.0, float("nan"))  # old samples expire
    assert b.value == 0.3


def test_perclos_fraction():
    p = Perclos(window=60)
    fps = 10
    # 60 s: closed during 15 s of it
    for i in range(600):
        t = i / fps
        val = p.update(t, 20 <= t < 35)
    assert val == pytest.approx(0.25, abs=0.01)


def test_perclos_window_slides():
    p = Perclos(window=10)
    for i in range(100):  # 10 s all closed
        p.update(i / 10, True)
    for i in range(100, 300):  # 20 s open
        v = p.update(i / 10, False)
    assert v == pytest.approx(0.0, abs=0.02)
    assert p.observed <= 10.2


def test_perclos_gaps_not_counted():
    p = Perclos(window=60, max_dt=0.5)
    p.update(0.0, True)
    p.update(0.1, True)
    p.update(0.2, None)  # unknown samples are skipped
    p.update(30.0, False)  # big gap: closed only holds for max_dt
    v = p.update(30.1, False)
    assert v == pytest.approx(0.6 / 0.7, abs=0.01)


def test_perclos_empty():
    assert Perclos().value(5.0) == 0.0
