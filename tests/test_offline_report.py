import math

import numpy as np
import pytest

from ddm.cli import main
from ddm.config import Config
from ddm.eyes import Event
from ddm.offline import (analyze_video, frame_row, read_events_csv, read_frames_csv, run_offline, state_events,
                         write_events_csv, write_frames_csv)
from ddm.pipeline import FrameAnalyzer, FrameResult
from ddm.report import render_html, summarize
from ddm.state import DriverState

from .synth import face68


def synthetic_rows(n=300, fps=30.0):
    """Frame rows from the real pipeline logic fed with synthetic landmarks (no video, no models)."""
    from .test_pipeline import FakePose

    fa = FrameAnalyzer(Config(), pose_estimator=FakePose())
    rows, events = [], []
    for i in range(n):
        t = i / fps
        ear = 0.05 if 150 <= i < 210 else (0.08 if 60 <= i < 66 else 0.3)
        r = fa.process_landmarks(t, face68(ear=ear), (480, 640, 3))
        rows.append(frame_row(i, r))
        events += r.events
    events += fa.finish(rows[-1]["t"])
    events += state_events(rows)
    return rows, events


def test_frame_row_formats_nan_as_empty():
    row = frame_row(3, FrameResult(t=0.1234567, face=False, state=DriverState.DISTRACTED, reasons=["no face 2s"]))
    assert row["frame"] == 3 and row["t"] == 0.1235 and row["ear"] == "" and row["state"] == "DISTRACTED"
    assert row["reasons"] == "no face 2s" and row["ms"] == ""


def test_state_events():
    rows = [{"t": i * 0.5, "state": s} for i, s in enumerate(["ALERT", "DROWSY", "DROWSY", "ALERT", "DISTRACTED"])]
    evs = state_events(rows)
    assert [(e.type, e.start, e.end) for e in evs] == [("drowsy", 0.5, 1.5), ("distracted", 2.0, 2.0)]
    assert state_events([]) == []


def test_csv_roundtrip(tmp_path):
    rows, events = synthetic_rows()
    write_frames_csv(rows, tmp_path / "frames.csv")
    write_events_csv(events, tmp_path / "events.csv")
    back = read_frames_csv(tmp_path / "frames.csv")
    assert len(back) == len(rows) and back[0]["state"] == "ALERT"
    ev = read_events_csv(tmp_path / "events.csv")
    assert [e.type for e in ev] == [e.type for e in events]
    assert {"blink", "eyes_closed", "drowsy"} <= {e.type for e in ev}


def test_summary_and_html():
    rows, events = synthetic_rows()
    s = summarize(rows, events, {"video": "clip.webm", "processing_fps": 25.0, "backend": "mediapipe"})
    assert s["counts"]["blink"] == 1 and s["counts"]["eyes_closed"] == 1
    assert s["state_share"]["DROWSY"] > 0 and s["face_ratio"] == 1.0
    assert s["blink_rate"] == pytest.approx(1 / (rows[-1]["t"] / 60))
    html = render_html(rows, events, {"video": "clip.webm"})
    assert html.startswith("<!doctype html>")
    assert "clip.webm" in html and "data:image/png;base64," in html and "Eyes closed (long)" in html


def test_html_escapes_and_handles_empty():
    html = render_html([], [], {"video": "<script>x</script>"})
    assert "<script>x</script>" not in html and "No events detected." in html
    assert math.isnan(summarize([], [])["blink_rate"])


@pytest.fixture
def tiny_video(tmp_path):
    import cv2

    p = tmp_path / "tiny.avi"
    w = cv2.VideoWriter(str(p), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (160, 120))
    for i in range(20):
        w.write(np.full((120, 160, 3), 40 + i * 5, np.uint8))
    w.release()
    return p


class StubDetector:
    """Every other frame has a 'face'."""

    def __init__(self):
        self.n = 0

    def __call__(self, img):
        from ddm.detect import Face

        self.n += 1
        return [Face((40, 20, 80, 90), 0.9)] if self.n % 2 else []


def test_analyze_video_with_stubs(tiny_video, tmp_path):
    from .test_pipeline import FakePose

    fa = FrameAnalyzer(detector=StubDetector(), landmarker=lambda img, f: face68(scale=40, cx=80, cy=60),
                       pose_estimator=FakePose())
    seen = []
    res = analyze_video(tiny_video, analyzer=fa, every=2, annotated=tmp_path / "a.mp4",
                        progress=lambda i, t: seen.append(i))
    assert res.meta["frames"] == 10 and seen == list(range(0, 20, 2))
    assert res.meta["fps"] == pytest.approx(10.0) and (tmp_path / "a.mp4").stat().st_size > 0
    assert sum(r["face"] for r in res.frames) == 5
    res = analyze_video(tiny_video, analyzer=FrameAnalyzer(detector=lambda i: [], pose_estimator=FakePose()),
                        max_seconds=0.45)
    assert res.meta["frames"] == 5


def test_run_offline_and_cli_report(tiny_video, tmp_path, monkeypatch, capsys):
    import ddm.offline as off

    real = off.analyze_video

    def fake_analyze(video, cfg=None, **kw):
        from .test_pipeline import FakePose

        return real(video, analyzer=FrameAnalyzer(cfg, detector=lambda i: [], pose_estimator=FakePose()), **kw)

    monkeypatch.setattr(off, "analyze_video", fake_analyze)
    out = tmp_path / "run"
    run_offline(tiny_video, out)
    assert {p.name for p in out.iterdir()} == {"frames.csv", "events.csv", "report.html"}
    assert main(["run", str(tiny_video), "-o", str(tmp_path / "r2"), "-q", "--no-report", "--landmarks", "lbf"]) == 0
    assert "events: " in capsys.readouterr().out
    (out / "report.html").unlink()
    assert main(["report", str(out)]) == 0
    assert (out / "report.html").exists()


def test_missing_video(tmp_path):
    with pytest.raises(FileNotFoundError):
        analyze_video(tmp_path / "nope.mp4", analyzer=FrameAnalyzer(detector=lambda i: []))


def test_event_duration():
    assert Event("yawn", 1.0, 3.5).duration == 2.5
