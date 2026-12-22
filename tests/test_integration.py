"""End-to-end runs with the real models on a generated, face-free video (no camera, no downloaded clips)."""
import numpy as np
import pytest

from ddm.cli import main
from ddm.offline import analyze_video, read_events_csv

from .conftest import requires_models

pytestmark = [requires_models, pytest.mark.models]


def _write_video(path, n=90, fps=30.0, size=(320, 240)):
    cv2 = pytest.importorskip("cv2")
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, size)
    assert vw.isOpened()
    rng = np.random.default_rng(0)
    for i in range(n):
        img = np.full((size[1], size[0], 3), 90 + i % 40, np.uint8)
        img += rng.integers(0, 12, img.shape, dtype=np.uint8)  # sensor-like noise, no face anywhere
        vw.write(img)
    vw.release()
    return path


@pytest.mark.parametrize("backend", ["mediapipe", "lbf"])
def test_pipeline_end_to_end_without_face(tmp_path, backend):
    from ddm.config import Config

    video = _write_video(tmp_path / "noface.avi")
    cfg = Config()
    cfg.landmarks.backend = backend
    res = analyze_video(video, cfg)
    assert len(res.frames) == 90
    assert not any(int(r["face"]) for r in res.frames)
    assert [e.type for e in res.events if e.type != "distracted"] == ["no_face"]
    assert res.frames[-1]["state"] == "DISTRACTED"  # no face for >= 2 s


def test_cli_run_end_to_end(tmp_path):
    video = _write_video(tmp_path / "noface.avi")
    out = tmp_path / "out"
    assert main(["run", str(video), "-o", str(out), "-q"]) == 0
    assert {p.name for p in out.iterdir()} >= {"frames.csv", "events.csv", "report.html"}
    assert "no_face" in {e.type for e in read_events_csv(out / "events.csv")}
    assert "<img" in (out / "report.html").read_text(encoding="utf-8")
