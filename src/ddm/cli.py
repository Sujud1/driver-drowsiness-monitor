"""Command line: ``ddm live | run | report | eval | bench | config``."""

from __future__ import annotations

import argparse
import sys
import time

from . import __version__
from .config import default_toml, load_config


def cmd_config(args) -> int:
    sys.stdout.write(default_toml())
    return 0


def cmd_live(args) -> int:
    """Webcam monitor. Frames are only displayed, never written to disk."""
    from ._cv import cv2 as _cv2
    from .alert import Beeper
    from .overlay import draw_overlay
    from .pipeline import FrameAnalyzer

    cv2 = _cv2()
    cfg = load_config(args.config)
    if args.no_beep:
        cfg.alert.enabled = False
    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print(f"cannot open camera {args.camera}", file=sys.stderr)
        return 2
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    fa, beeper = FrameAnalyzer(cfg), Beeper(cfg.alert)
    win = "driver-drowsiness-monitor (q / Esc to quit)"
    t_start, fps, last = time.perf_counter(), 0.0, None
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if args.mirror:
                frame = cv2.flip(frame, 1)
            now = time.perf_counter()
            t = now - t_start
            res = fa.process(frame, t)
            beeper.update(t, res.state)
            if last is not None:
                fps = 0.9 * fps + 0.1 * (1.0 / max(now - last, 1e-6)) if fps else 1.0 / max(now - last, 1e-6)
            last = now
            cv2.imshow(win, draw_overlay(frame, res, fps))
            if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="ddm", description="Driver drowsiness and distraction monitor (CPU).")
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("config", help="print the default configuration (TOML)")
    s.set_defaults(func=cmd_config)

    s = sub.add_parser("live", help="run on a webcam with overlay and beep (nothing is recorded)")
    s.add_argument("--camera", type=int, default=0, help="camera index (default 0)")
    s.add_argument("--config", help="TOML file overriding the defaults")
    s.add_argument("--width", type=int, default=640)
    s.add_argument("--height", type=int, default=480)
    s.add_argument("--mirror", action="store_true", help="flip the image horizontally")
    s.add_argument("--no-beep", action="store_true", help="disable the audible alert")
    s.set_defaults(func=cmd_live)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
