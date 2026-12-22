"""Evaluation: match detected events to hand labels (precision / recall / F1 per type) and benchmark FPS.

Label files (``eval/labels/<clip>.json``)::

    {"clip": "blinking", "file": "blinking.webm", "duration": 5.83,
     "events": [{"type": "blink", "start": 0.97, "end": 1.43}, ...],
     "negative_types": ["yawn", "look_away"]}

``negative_types`` lists types the labeller checked and found absent: false
positives of those types are counted for the clip. Events of type ``ignore``
mark ambiguous stretches (e.g. eyes rolled down behind lowered lids):
detections overlapping them are neither counted as hits nor as false positives. Event types that are
neither labelled nor listed as negatives are not scored on that clip.

Matching is one-to-one per type: a detection matches a label of the same type
if their intervals overlap once the label is widened by ``tolerance`` seconds
on both sides; pairs are taken greedily by overlap.
"""

from __future__ import annotations

import json
import platform
import statistics
import time
from dataclasses import dataclass, field
from pathlib import Path

from .eyes import Event

EVAL_TYPES = ["blink", "eyes_closed", "eye_closure", "yawn", "look_away"]


@dataclass
class Counts:
    tp: int = 0
    fp: int = 0
    fn: int = 0

    def __iadd__(self, o: Counts) -> Counts:
        self.tp, self.fp, self.fn = self.tp + o.tp, self.fp + o.fp, self.fn + o.fn
        return self

    @property
    def precision(self) -> float:
        return self.tp / (self.tp + self.fp) if self.tp + self.fp else float("nan")

    @property
    def recall(self) -> float:
        return self.tp / (self.tp + self.fn) if self.tp + self.fn else float("nan")

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if p == p and r == r and p + r > 0 else float("nan")


def _overlap(a: Event, b: Event, tol: float) -> float:
    return min(a.end, b.end + tol) - max(a.start, b.start - tol)


def match_events(pred: list[Event], gt: list[Event], tolerance: float = 0.3) -> tuple[Counts, list[tuple[Event, Event]]]:
    """One-to-one greedy matching of same-type intervals. Returns counts and matched (pred, gt) pairs."""
    pairs = []
    for i, p in enumerate(pred):
        for j, g in enumerate(gt):
            if p.type == g.type:
                ov = _overlap(p, g, tolerance)
                if ov >= 0:
                    pairs.append((ov, i, j))
    pairs.sort(key=lambda x: -x[0])
    used_p, used_g, matched = set(), set(), []
    for _, i, j in pairs:
        if i not in used_p and j not in used_g:
            used_p.add(i)
            used_g.add(j)
            matched.append((pred[i], gt[j]))
    tp = len(matched)
    return Counts(tp, len(pred) - tp, len(gt) - tp), matched


def with_eye_closure(events: list[Event]) -> list[Event]:
    """Add a merged ``eye_closure`` type = blink or eyes_closed (scores closure detection
    without penalising a long blink that was reported as eyes_closed or vice versa)."""
    return events + [Event("eye_closure", e.start, e.end, e.peak) for e in events
                     if e.type in ("blink", "eyes_closed")]


def load_labels(path: str | Path) -> dict:
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    d["events"] = [Event(e["type"], float(e["start"]), float(e["end"])) for e in d.get("events", [])]
    d.setdefault("negative_types", [])
    return d


def scored_types(label: dict) -> set[str]:
    types = {e.type for e in label["events"]} | set(label["negative_types"])
    if types & {"blink", "eyes_closed"}:
        types.add("eye_closure")
    return types & set(EVAL_TYPES)


def evaluate_clip(pred: list[Event], label: dict, tolerance: float = 0.3) -> dict[str, Counts]:
    types = scored_types(label)
    ignore = [e for e in label["events"] if e.type == "ignore"]
    pred = [e for e in pred if e.type in EVAL_TYPES
            and not any(min(e.end, g.end) > max(e.start, g.start) for g in ignore)]
    pred = with_eye_closure(pred)
    gt = with_eye_closure([e for e in label["events"] if e.type != "ignore"])
    out = {}
    for t in sorted(types):
        out[t], _ = match_events([e for e in pred if e.type == t], [e for e in gt if e.type == t], tolerance)
    return out


@dataclass
class EvalReport:
    per_clip: dict[str, dict[str, Counts]] = field(default_factory=dict)
    totals: dict[str, Counts] = field(default_factory=dict)
    fps: dict[str, float] = field(default_factory=dict)

    def add(self, clip: str, counts: dict[str, Counts], fps: float | None = None) -> None:
        self.per_clip[clip] = counts
        for t, c in counts.items():
            self.totals.setdefault(t, Counts())
            self.totals[t] += c
        if fps is not None:
            self.fps[clip] = fps


def fmt(v: float, pct: bool = True) -> str:
    if v != v:
        return "n/a"
    return f"{v:.0%}" if pct else f"{v:.2f}"


def markdown_table(totals: dict[str, Counts]) -> str:
    lines = ["| event | labelled | detected | TP | precision | recall | F1 |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for t in EVAL_TYPES:
        if t in totals:
            c = totals[t]
            lines.append(f"| {t} | {c.tp + c.fn} | {c.tp + c.fp} | {c.tp} | {fmt(c.precision)} | "
                         f"{fmt(c.recall)} | {fmt(c.f1)} |")
    return "\n".join(lines)


def run_eval(labels_dir: str | Path, clips_dir: str | Path, cfg=None, tolerance: float = 0.3,
             progress=None) -> EvalReport:
    """Run the offline pipeline on every labelled clip that is present and score it."""
    from .offline import analyze_video

    rep = EvalReport()
    for lp in sorted(Path(labels_dir).glob("*.json")):
        label = load_labels(lp)
        video = Path(clips_dir) / label["file"]
        if not video.is_file():
            if progress:
                progress(f"skip {label['clip']}: {video} missing (run scripts/fetch_eval_clips.py)")
            continue
        res = analyze_video(video, cfg)
        rep.add(label["clip"], evaluate_clip(res.events, label, tolerance), res.meta["processing_fps"])
        if progress:
            progress(f"{label['clip']}: {res.meta['frames']} frames, {res.meta['processing_fps']:.1f} FPS")
    return rep


# --------------------------------------------------------------------------- benchmark

def cpu_name() -> str:
    """Human-readable CPU model (best effort, no extra dependencies)."""
    try:
        if platform.system() == "Windows":
            import winreg

            key = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
            return str(winreg.QueryValueEx(key, "ProcessorNameString")[0]).strip()
        if platform.system() == "Linux":
            for line in Path("/proc/cpuinfo").read_text().splitlines():
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
        if platform.system() == "Darwin":
            import subprocess

            return subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
    except Exception:
        pass
    return platform.processor() or platform.machine()


def machine_info() -> str:
    import os

    cpu = cpu_name()
    return f"{platform.system()} {platform.release()}, {cpu}, {os.cpu_count()} logical CPUs, Python {platform.python_version()}"


def benchmark(video: str | Path, cfg=None, frames: int = 300, width: int | None = None, warmup: int = 10) -> dict:
    """Per-stage median milliseconds and end-to-end FPS of :meth:`FrameAnalyzer.process`.

    ``width`` resizes frames first (e.g. 640 for a typical 640x480 webcam).
    Decoding time is excluded, as a camera delivers frames by itself.
    """
    from ._cv import cv2 as _cv2
    from .offline import iter_video
    from .pipeline import FrameAnalyzer

    cv2 = _cv2()
    fa = FrameAnalyzer(cfg)
    stages: dict[str, list[float]] = {"detect": [], "landmarks": [], "logic": []}
    totals, shape = [], None
    for i, (idx, t, frame, fps) in enumerate(iter_video(video)):
        if i >= frames + warmup:
            break
        if width and frame.shape[1] != width:
            frame = cv2.resize(frame, (width, round(frame.shape[0] * width / frame.shape[1])),
                               interpolation=cv2.INTER_AREA)
        shape = frame.shape
        t0 = time.perf_counter()
        r = fa.process(frame, t)
        dt = (time.perf_counter() - t0) * 1e3
        if i >= warmup:
            totals.append(dt)
            for k in stages:
                stages[k].append(r.timings.get(k, 0.0))
    if not totals:
        raise ValueError(f"no frames read from {video}")
    med = statistics.median(totals)
    return {
        "backend": fa.cfg.landmarks.backend,
        "resolution": f"{shape[1]}x{shape[0]}",
        "frames": len(totals),
        "ms": {k: statistics.median(v) for k, v in stages.items()},
        "ms_total": med,
        "fps": 1000.0 / med if med > 0 else float("inf"),
        "fps_mean": 1000.0 * len(totals) / sum(totals),
    }
