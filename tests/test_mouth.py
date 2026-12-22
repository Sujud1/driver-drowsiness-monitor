import math

import numpy as np
import pytest

from ddm.mouth import YawnDetector, mouth_aspect_ratio

from .synth import face68


@pytest.mark.parametrize("mar", [0.0, 0.2, 0.7])
def test_mar_synthetic(mar):
    assert mouth_aspect_ratio(face68(mar=mar)) == pytest.approx(mar)


def test_mar_bad_input():
    with pytest.raises(ValueError):
        mouth_aspect_ratio(np.zeros((20, 2)))
    assert math.isnan(mouth_aspect_ratio(np.zeros((68, 2))))


def run(det, series, fps=10.0):
    out = []
    for i, m in enumerate(series):
        ev = det.update(i / fps, m)
        if ev:
            out.append(ev)
    return out


def test_yawn_detected():
    det = YawnDetector()
    evs = run(det, [0.05] * 10 + [0.8] * 30 + [0.05] * 10)  # 3 s open
    assert [e.type for e in evs] == ["yawn"]
    assert evs[0].duration == pytest.approx(3.0)
    assert evs[0].peak == pytest.approx(0.8)
    assert det.count_since(0) == 1


def test_talking_is_not_a_yawn():
    series = ([0.05] * 3 + [0.6] * 4) * 10  # 0.4 s openings
    assert run(YawnDetector(), series) == []


def test_open_for_and_flush():
    det = YawnDetector()
    run(det, [0.05] * 5 + [0.9] * 25)
    assert det.open_for(2.9) == pytest.approx(2.4)
    ev = det.flush(2.9)
    assert ev and ev.type == "yawn"
    assert det.flush(3.0) is None


def test_nan_gap_ends_yawn():
    det = YawnDetector(max_gap=0.5)
    evs = run(det, [0.05] * 2 + [0.9] * 20 + [float("nan")] * 10)
    assert [e.type for e in evs] == ["yawn"]
    assert evs[0].end == pytest.approx(2.1)


def test_count_since_window():
    det = YawnDetector()
    det.yawns = [10.0, 50.0, 100.0]
    assert det.count_since(40.0) == 2


def test_threshold_validation():
    with pytest.raises(ValueError):
        YawnDetector(open_thr=0.3, close_thr=0.5)
