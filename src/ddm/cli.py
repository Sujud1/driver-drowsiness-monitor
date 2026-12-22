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


def _cfg(args):
    cfg = load_config(args.config)
    if getattr(args, "landmarks", None):
        cfg.landmarks.backend = args.landmarks
    return cfg


def cmd_run(args) -> int:
    """Offline analysis of a video file."""
    from .offline import run_offline

    cfg = _cfg(args)
    last = [-1.0]

    def progress(idx, t):
        if not args.quiet and t - last[0] >= 5.0:
            last[0] = t
            print(f"\r  {t:6.1f} s analysed", end="", file=sys.stderr, flush=True)

    res = run_offline(args.video, args.out, cfg, every=args.every, annotated=args.annotated,
                      report=not args.no_report, max_seconds=args.max_seconds, progress=progress)
    if not args.quiet:
        print(file=sys.stderr)
    m = res.meta
    counts = {}
    for e in res.events:
        counts[e.type] = counts.get(e.type, 0) + 1
    print(f"{m['video']}: {m['frames']} frames, {m['duration']:.1f} s, {m['processing_fps']:.1f} FPS processing")
    print("events: " + (", ".join(f"{k}={v}" for k, v in sorted(counts.items())) or "none"))
    print(f"wrote {args.out}/frames.csv, events.csv" + ("" if args.no_report else ", report.html")
          + (", annotated.mp4" if args.annotated else ""))
    return 0


def cmd_report(args) -> int:
    """Rebuild report.html from an existing frames.csv / events.csv."""
    from pathlib import Path

    from .offline import read_events_csv, read_frames_csv
    from .report import build_report

    d = Path(args.dir)
    out = build_report(read_frames_csv(d / "frames.csv"), read_events_csv(d / "events.csv"),
                       {"video": d.name}, d / "report.html")
    print(f"wrote {out}")
    return 0


def cmd_eval(args) -> int:
    """Precision / recall per event type on the labelled clips."""
    from .evaluate import markdown_table, run_eval

    backends = ["mediapipe", "lbf"] if args.landmarks == "both" else [args.landmarks]
    out = []
    for b in backends:
        cfg = load_config(args.config)
        cfg.landmarks.backend = b
        rep = run_eval(args.labels, args.clips, cfg, args.tolerance,
                       progress=None if args.quiet else (lambda m: print("  " + m, file=sys.stderr)))
        if not rep.per_clip:
            print("no labelled clips found - run: python scripts/fetch_eval_clips.py", file=sys.stderr)
            return 2
        out.append(f"### landmarks = {b} ({len(rep.per_clip)} clips, tolerance {args.tolerance} s)\n\n"
                   + markdown_table(rep.totals))
    text = "\n\n".join(out)
    print(text)
    if args.write:
        from pathlib import Path

        Path(args.write).write_text(text + "\n", encoding="utf-8")
    return 0


def cmd_bench(args) -> int:
    """CPU benchmark: per-stage ms and FPS on a video."""
    from .evaluate import benchmark, machine_info

    backends = ["mediapipe", "lbf"] if args.landmarks == "both" else [args.landmarks]
    print(machine_info())
    print("| landmarks | resolution | detect ms | landmarks ms | logic ms | total ms | FPS |")
    print("|---|---|---:|---:|---:|---:|---:|")
    for b in backends:
        for w in args.width or [None]:
            cfg = load_config(args.config)
            cfg.landmarks.backend = b
            r = benchmark(args.video, cfg, frames=args.frames, width=w)
            m = r["ms"]
            print(f"| {b} | {r['resolution']} | {m['detect']:.1f} | {m['landmarks']:.1f} | {m['logic']:.1f} | "
                  f"{r['ms_total']:.1f} | {r['fps']:.0f} |", flush=True)
    return 0


def cmd_live(args) -> int:
    """Webcam monitor. Frames are only displayed, never written to disk."""
    from ._cv import cv2 as _cv2
    from .alert import Beeper
    from .overlay import draw_overlay
    from .pipeline import FrameAnalyzer

    cv2 = _cv2()
    cfg = _cfg(args)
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
    s.add_argument("--landmarks", choices=["mediapipe", "lbf"], help="landmark backend (default from config)")
    s.set_defaults(func=cmd_live)

    s = sub.add_parser("run", help="analyse a video file -> frames.csv, events.csv, report.html")
    s.add_argument("video", help="input video file")
    s.add_argument("-o", "--out", default="out/run", help="output folder (default out/run)")
    s.add_argument("--config", help="TOML file overriding the defaults")
    s.add_argument("--landmarks", choices=["mediapipe", "lbf"], help="landmark backend (default from config)")
    s.add_argument("--every", type=int, default=1, help="process every n-th frame (default 1)")
    s.add_argument("--max-seconds", type=float, default=None, help="stop after this much video time")
    s.add_argument("--annotated", action="store_true", help="also write annotated.mp4 with the overlay")
    s.add_argument("--no-report", action="store_true", help="skip report.html")
    s.add_argument("-q", "--quiet", action="store_true")
    s.set_defaults(func=cmd_run)

    s = sub.add_parser("eval", help="precision/recall per event type on labelled clips")
    s.add_argument("--labels", default="eval/labels", help="folder with label JSON files")
    s.add_argument("--clips", default="eval/clips", help="folder with the downloaded clips")
    s.add_argument("--config", help="TOML file overriding the defaults")
    s.add_argument("--landmarks", choices=["mediapipe", "lbf", "both"], default="mediapipe")
    s.add_argument("--tolerance", type=float, default=0.3, help="matching tolerance in seconds (default 0.3)")
    s.add_argument("--write", help="also write the markdown tables to this file")
    s.add_argument("-q", "--quiet", action="store_true")
    s.set_defaults(func=cmd_eval)

    s = sub.add_parser("bench", help="CPU speed benchmark on a video (per-stage ms, FPS)")
    s.add_argument("video")
    s.add_argument("--config", help="TOML file overriding the defaults")
    s.add_argument("--landmarks", choices=["mediapipe", "lbf", "both"], default="both")
    s.add_argument("--frames", type=int, default=300)
    s.add_argument("--width", type=int, action="append", help="resize frames to this width (repeatable)")
    s.set_defaults(func=cmd_bench)

    s = sub.add_parser("report", help="rebuild report.html from frames.csv + events.csv in a folder")
    s.add_argument("dir", help="folder written by `ddm run`")
    s.set_defaults(func=cmd_report)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
