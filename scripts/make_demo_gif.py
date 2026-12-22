"""Build docs/demo.gif from openly licensed evaluation clips, with the live overlay drawn.

Only third-party, openly licensed footage is used (see SOURCES.md); never webcam recordings.
Fetch the clips first:

    python scripts/fetch_eval_clips.py blinking rolling_eyes interview_baek
    python scripts/make_demo_gif.py                    # -> docs/demo.gif

The short events in these clips are below the default alarm durations, so the demo lowers
two thresholds (stated in the caption on every frame): eyes closed >= 1.0 s for DROWSY
(default 1.5 s) and looking away >= 0.5 s for DISTRACTED (default 2.0 s).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from ddm._cv import cv2 as _cv2
from ddm.config import Config
from ddm.offline import iter_video
from ddm.overlay import draw_overlay
from ddm.pipeline import FrameAnalyzer

ROOT = Path(__file__).resolve().parents[1]
CLIPS = ROOT / "eval" / "clips"

PLECLOWN = "Clement Bucco-Lechat, CC BY-SA 3.0"
FCSEOUL = "FC SEOUL, CC BY 3.0"
SEGMENTS = [
    # clip id, start s, end s (None = clip end), hold last frame s, credit
    ("blinking", 0.8, 3.8, 0.0, PLECLOWN),
    ("rolling_eyes", 5.6, None, 1.2, PLECLOWN),
    ("interview_baek", 32.0, 35.6, 0.0, FCSEOUL),
]


def demo_config() -> Config:
    cfg = Config()
    cfg.state.eyes_closed_seconds = 1.0
    cfg.state.look_away_seconds = 0.5
    return cfg


def caption(img: np.ndarray, text: str) -> np.ndarray:
    cv2 = _cv2()
    h, w = img.shape[:2]
    bar = int(h * 0.075)
    out = np.concatenate([img, np.full((bar, w, 3), 25, np.uint8)])
    cv2.putText(out, text, (8, h + int(bar * 0.68)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (225, 225, 225), 1,
                cv2.LINE_AA)
    return out


def segment_frames(clip: str, start: float, end: float | None, width: int, step: int, credit: str):
    """Analyse the clip from its start (so the baseline and head-pose calibration are learned),
    keep every ``step``-th annotated frame in [start, end]."""
    cv2 = _cv2()
    path = next(CLIPS.glob(f"{clip}.*"), None)
    if path is None:
        sys.exit(f"missing clip {clip!r}: run  python scripts/fetch_eval_clips.py {clip}")
    fa = FrameAnalyzer(demo_config())
    out = []
    for idx, t, frame, _ in iter_video(path):
        if end is not None and t > end:
            break
        h, w = frame.shape[:2]
        small = cv2.resize(frame, (width, round(h * width / w)), interpolation=cv2.INTER_AREA)
        r = fa.process(small, t)
        if t >= start and idx % step == 0:
            img = draw_overlay(small, r)
            img = caption(img, f"{clip} - {credit} - demo thresholds: closed 1.0 s, away 0.5 s")
            out.append(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("-o", "--out", default=str(ROOT / "docs" / "demo.gif"))
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--fps", type=float, default=10.0, help="GIF frame rate (source is ~30 FPS)")
    args = ap.parse_args(argv)

    step = max(1, round(30 / args.fps))
    frames, durations = [], []
    ms = round(1000 * step / 30)
    for clip, start, end, hold, credit in SEGMENTS:
        seg = segment_frames(clip, start, end, args.width, step, credit)
        frames += seg
        durations += [ms] * len(seg)
        durations[-1] += round(hold * 1000)
        print(f"{clip}: {len(seg)} frames")

    # one shared palette keeps the file small and avoids flicker between frames
    pal = Image.fromarray(np.concatenate(frames[:: max(1, len(frames) // 12)])).quantize(
        colors=128, method=Image.Quantize.MEDIANCUT)
    imgs = [Image.fromarray(f).quantize(palette=pal, dither=Image.Dither.NONE) for f in frames]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    imgs[0].save(out, save_all=True, append_images=imgs[1:], duration=durations, loop=0, optimize=True)
    print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB, {len(imgs)} frames)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
