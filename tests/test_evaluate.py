import json

import pytest

from ddm.evaluate import (Counts, EvalReport, evaluate_clip, load_labels, markdown_table, match_events,
                          scored_types, with_eye_closure)
from ddm.eyes import Event


def E(t, a, b):
    return Event(t, a, b)


def test_counts_metrics():
    c = Counts(8, 2, 4)
    assert c.precision == 0.8 and c.recall == pytest.approx(8 / 12)
    assert c.f1 == pytest.approx(2 * 0.8 * (8 / 12) / (0.8 + 8 / 12))
    z = Counts()
    assert z.precision != z.precision and z.f1 != z.f1  # NaN when undefined


def test_match_one_to_one_with_tolerance():
    gt = [E("blink", 1.0, 1.2), E("blink", 3.0, 3.2)]
    pred = [E("blink", 1.05, 1.15), E("blink", 1.1, 1.3), E("blink", 3.45, 3.5), E("yawn", 1.0, 1.2)]
    c, matched = match_events(pred, gt, tolerance=0.3)
    # second prediction on the first blink is a duplicate (FP); 3.45 is within 0.3 s of 3.2
    assert (c.tp, c.fp, c.fn) == (2, 2, 0)
    c, _ = match_events(pred, gt, tolerance=0.1)
    assert (c.tp, c.fn) == (1, 1)


def test_match_prefers_largest_overlap():
    gt = [E("blink", 0.0, 1.0), E("blink", 1.1, 2.0)]
    pred = [E("blink", 0.9, 1.9)]
    _, matched = match_events(pred, gt, tolerance=0.0)
    assert matched[0][1].start == 1.1


def test_eye_closure_merges_types():
    evs = with_eye_closure([E("blink", 0, 0.2), E("eyes_closed", 1, 2), E("yawn", 3, 5)])
    assert [e.type for e in evs].count("eye_closure") == 2


def test_evaluate_clip_scores_only_labelled_or_negative_types():
    label = {"events": [E("blink", 1.0, 1.2), E("eyes_closed", 2.0, 3.0)], "negative_types": ["yawn"]}
    pred = [E("eyes_closed", 1.0, 1.6), E("eyes_closed", 2.1, 2.9), E("yawn", 4, 6), E("look_away", 1, 4),
            E("drowsy", 2, 3)]
    res = evaluate_clip(pred, label)
    assert set(res) == {"blink", "eyes_closed", "eye_closure", "yawn"}  # look_away not scored here
    assert (res["blink"].tp, res["blink"].fn) == (0, 1)
    assert (res["eyes_closed"].tp, res["eyes_closed"].fp) == (1, 1)
    assert (res["eye_closure"].tp, res["eye_closure"].fp, res["eye_closure"].fn) == (2, 0, 0)
    assert res["yawn"].fp == 1


def test_ignore_intervals():
    label = {"events": [E("blink", 1.0, 1.2), E("ignore", 3.0, 4.0)], "negative_types": []}
    pred = [E("blink", 1.0, 1.2), E("blink", 3.5, 3.6), E("blink", 6.0, 6.1)]
    res = evaluate_clip(pred, label)
    assert (res["blink"].tp, res["blink"].fp, res["blink"].fn) == (1, 1, 0)  # only the 6.0 s one is an FP


def test_load_labels_and_scored_types(tmp_path):
    p = tmp_path / "c.json"
    p.write_text(json.dumps({"clip": "c", "file": "c.webm", "events": [{"type": "look_away", "start": 1, "end": 2}]}))
    lab = load_labels(p)
    assert lab["negative_types"] == [] and lab["events"][0].duration == 1
    assert scored_types(lab) == {"look_away"}


def test_report_and_table():
    rep = EvalReport()
    rep.add("a", {"blink": Counts(3, 1, 0)}, fps=20.0)
    rep.add("b", {"blink": Counts(1, 0, 1), "yawn": Counts(0, 0, 0)})
    assert (rep.totals["blink"].tp, rep.totals["blink"].fn) == (4, 1) and rep.fps == {"a": 20.0}
    md = markdown_table(rep.totals)
    assert "| blink | 5 | 5 | 4 | 80% | 80% | 80% |" in md
    assert "| yawn | 0 | 0 | 0 | n/a | n/a | n/a |" in md


# ---------------------------------------------------------------- run_eval / benchmark / CLI (stubbed, no models)

def _stub_analyzer(monkeypatch):
    import ddm.pipeline as pl

    from .test_pipeline import FakePose
    from .synth import face68

    class StubFA(pl.FrameAnalyzer):
        def __init__(self, cfg=None, **kw):
            n = {"i": 0}

            def det(img):
                from ddm.detect import Face

                return [Face((40, 20, 80, 90), 0.9)]

            def lm(img, face):
                n["i"] += 1
                return face68(ear=0.03 if 8 <= n["i"] < 11 else 0.3, scale=40, cx=80, cy=60)

            super().__init__(cfg, detector=det, landmarker=lm, pose_estimator=FakePose())

    monkeypatch.setattr(pl, "FrameAnalyzer", StubFA)
    import ddm.offline as off

    monkeypatch.setattr(off, "FrameAnalyzer", StubFA)
    return StubFA


@pytest.fixture
def eval_dirs(tmp_path):
    import cv2
    import numpy as np

    clips, labels = tmp_path / "clips", tmp_path / "labels"
    clips.mkdir()
    labels.mkdir()
    w = cv2.VideoWriter(str(clips / "a.avi"), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (160, 120))
    for _ in range(30):
        w.write(np.full((120, 160, 3), 90, np.uint8))
    w.release()
    (labels / "a.json").write_text(json.dumps({"clip": "a", "file": "a.avi", "events": [
        {"type": "blink", "start": 0.7, "end": 1.0}], "negative_types": ["yawn"]}))
    (labels / "missing.json").write_text(json.dumps({"clip": "m", "file": "nope.avi", "events": []}))
    return clips, labels


def test_run_eval_end_to_end(eval_dirs, monkeypatch):
    from ddm.evaluate import run_eval

    _stub_analyzer(monkeypatch)
    clips, labels = eval_dirs
    msgs = []
    rep = run_eval(labels, clips, progress=msgs.append)
    assert list(rep.per_clip) == ["a"] and any("skip m" in m for m in msgs)
    assert rep.totals["blink"].tp == 1 and rep.totals["yawn"].fp == 0


def test_benchmark_and_cli(eval_dirs, monkeypatch, capsys, tmp_path):
    from ddm.cli import main
    from ddm.evaluate import benchmark, machine_info

    _stub_analyzer(monkeypatch)
    clips, labels = eval_dirs
    r = benchmark(clips / "a.avi", frames=10, width=80, warmup=2)
    assert r["frames"] == 10 and r["resolution"] == "80x60" and r["fps"] > 0
    assert set(r["ms"]) == {"detect", "landmarks", "logic"}
    assert "Python" in machine_info()
    with pytest.raises(FileNotFoundError):
        benchmark(tmp_path / "none.avi")
    assert main(["bench", str(clips / "a.avi"), "--frames", "5", "--landmarks", "lbf"]) == 0
    out = capsys.readouterr().out
    assert "| lbf |" in out and "FPS" in out
    md = tmp_path / "res.md"
    assert main(["eval", "--labels", str(labels), "--clips", str(clips), "--landmarks", "both", "-q",
                 "--write", str(md)]) == 0
    assert "landmarks = lbf" in md.read_text() and "| blink |" in md.read_text()
    assert main(["eval", "--labels", str(tmp_path), "--clips", str(clips), "-q"]) == 2
