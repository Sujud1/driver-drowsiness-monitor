"""Offline mode: analyse a video file and write a CSV timeline, an events CSV and an HTML report."""

from __future__ import annotations

import csv
import math
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ._cv import cv2 as _cv2
from .config import Config
from .eyes import Event
from .pipeline import FrameAnalyzer, FrameResult

FRAME_FIELDS = ["frame", "t", "face", "ear", "ear_raw", "ear_close_thr", "eyes_closed", "mar", "yaw", "pitch",
                "roll", "perclos", "blinks", "yawns", "looking_away", "state", "reasons", "ms"]
EVENT_FIELDS = ["type", "start", "end", "duration", "peak"]


@dataclass
class RunResult:
    frames: list[dict]
    events: list[Event]
    meta: dict = field(default_factory=dict)


def frame_row(idx: int, r: FrameResult) -> dict:
    def num(v, nd=4):
        return "" if v is None or (isinstance(v, float) and math.isnan(v)) else round(float(v), nd)

    return {
        "frame": idx, "t": round(r.t, 4), "face": int(r.face), "ear": num(r.ear), "ear_raw": num(r.ear_raw),
        "ear_close_thr": num(r.ear_close_thr), "eyes_closed": int(r.eyes_closed), "mar": num(r.mar),
        "yaw": num(r.yaw, 2), "pitch": num(r.pitch, 2), "roll": num(r.roll, 2), "perclos": num(r.perclos),
        "blinks": r.blinks, "yawns": r.yawns, "looking_away": int(r.looking_away), "state": r.state.value,
        "reasons": "; ".join(r.reasons), "ms": num(sum(r.timings.values()), 2) if r.timings else "",
    }


def state_events(frames: list[dict]) -> list[Event]:
    """DROWSY / DISTRACTED episodes from the per-frame state column, as events."""
    out, cur, start = [], None, 0.0
    for row in frames + [{"t": frames[-1]["t"] if frames else 0.0, "state": None}]:
        st = row["state"]
        if st != cur:
            if cur in ("DROWSY", "DISTRACTED"):
                out.append(Event(cur.lower(), start, float(row["t"])))
            cur, start = st, float(row["t"])
    return out


def iter_video(path: str | Path, every: int = 1) -> Iterator[tuple[int, float, np.ndarray, float]]:
    """Yield (frame index, time s, frame, fps). Time comes from the frame index and the file's FPS."""
    cv2 = _cv2()
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(f"cannot open video {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    if not 1.0 <= fps <= 240.0:
        fps = 30.0
    idx = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if idx % every == 0:
                yield idx, idx / fps, frame, fps
            idx += 1
    finally:
        cap.release()


def analyze_video(path: str | Path, cfg: Config | None = None, *, analyzer: FrameAnalyzer | None = None,
                  every: int = 1, annotated: str | Path | None = None, max_seconds: float | None = None,
                  progress: Callable[[int, float], None] | None = None) -> RunResult:
    """Run the full pipeline over a video file.

    ``every`` processes every n-th frame (faster, coarser timeline);
    ``annotated`` writes a copy of the video with the overlay drawn.
    """
    cv2 = _cv2()
    fa = analyzer or FrameAnalyzer(cfg)
    rows, events, writer = [], [], None
    t_last, fps, n = 0.0, 0.0, 0
    wall0 = time.perf_counter()
    try:
        for idx, t, frame, fps in iter_video(path, every):
            if max_seconds is not None and t > max_seconds:
                break
            r = fa.process(frame, t)
            rows.append(frame_row(idx, r))
            events.extend(r.events)
            t_last, n = t, n + 1
            if annotated:
                from .overlay import draw_overlay

                if writer is None:
                    Path(annotated).parent.mkdir(parents=True, exist_ok=True)
                    h, w = frame.shape[:2]
                    writer = cv2.VideoWriter(str(annotated), cv2.VideoWriter_fourcc(*"mp4v"), fps / every, (w, h))
                writer.write(draw_overlay(frame, r))
            if progress:
                progress(idx, t)
    finally:
        if writer is not None:
            writer.release()
    events.extend(fa.finish(t_last))
    events.extend(state_events(rows))
    events.sort(key=lambda e: (e.start, e.type))
    wall = time.perf_counter() - wall0
    meta = {"video": Path(path).name, "fps": fps, "frames": n, "duration": t_last, "every": every,
            "processing_fps": n / wall if wall > 0 else 0.0, "backend": fa.cfg.landmarks.backend}
    return RunResult(rows, events, meta)


def write_frames_csv(rows: list[dict], path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FRAME_FIELDS)
        w.writeheader()
        w.writerows(rows)


def write_events_csv(events: list[Event], path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(EVENT_FIELDS)
        for e in events:
            peak = "" if math.isnan(e.peak) else round(e.peak, 4)
            w.writerow([e.type, round(e.start, 3), round(e.end, 3), round(e.duration, 3), peak])


def read_frames_csv(path: str | Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def read_events_csv(path: str | Path) -> list[Event]:
    with open(path, newline="", encoding="utf-8") as f:
        return [Event(r["type"], float(r["start"]), float(r["end"]), float(r["peak"]) if r["peak"] else float("nan"))
                for r in csv.DictReader(f)]


def run_offline(video: str | Path, out_dir: str | Path, cfg: Config | None = None, *, every: int = 1,
                annotated: bool = False, report: bool = True, max_seconds: float | None = None,
                progress: Callable[[int, float], None] | None = None) -> RunResult:
    """``ddm run``: analyse ``video`` and write frames.csv, events.csv and report.html into ``out_dir``."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    res = analyze_video(video, cfg, every=every, annotated=out / "annotated.mp4" if annotated else None,
                        max_seconds=max_seconds, progress=progress)
    write_frames_csv(res.frames, out / "frames.csv")
    write_events_csv(res.events, out / "events.csv")
    if report:
        from .report import build_report

        build_report(res.frames, res.events, res.meta, out / "report.html")
    return res
