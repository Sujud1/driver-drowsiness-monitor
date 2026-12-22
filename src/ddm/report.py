"""HTML report for an offline run: summary, time-series charts with state bands, events table.

Charts are rendered with matplotlib and embedded as base64 PNG, so the report
is a single self-contained file.
"""

from __future__ import annotations

import base64
import io
import math
from collections import Counter
from importlib import resources
from pathlib import Path

import numpy as np

from .eyes import Event

# Reference palette (validated): categorical slots 1-2, status colours for states, neutral inks.
SERIES_1, SERIES_2 = "#257de0", "#f47230"
STATE_COLORS = {"ALERT": "#0aac23", "DISTRACTED": "#f18a59", "DROWSY": "#dc3c3d"}
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e5e5e5"
EVENT_LABELS = {"blink": "Blinks", "eyes_closed": "Eyes closed (long)", "yawn": "Yawns",
                "look_away": "Looking away", "no_face": "No face", "drowsy": "DROWSY episodes",
                "distracted": "DISTRACTED episodes"}


def _col(rows: list[dict], key: str) -> np.ndarray:
    out = []
    for r in rows:
        v = r.get(key, "")
        try:
            out.append(float(v) if v != "" else math.nan)
        except (TypeError, ValueError):
            out.append(math.nan)
    return np.array(out, dtype=float)


def summarize(rows: list[dict], events: list[Event], meta: dict | None = None) -> dict:
    meta = meta or {}
    t = _col(rows, "t")
    dur = float(t[-1] - t[0]) if len(t) > 1 else 0.0
    states = [r["state"] for r in rows]
    share = {s: (states.count(s) / len(states) if states else 0.0) for s in STATE_COLORS}
    counts = Counter(e.type for e in events)
    minutes = dur / 60 if dur > 0 else float("nan")
    face = _col(rows, "face")
    return {
        "duration": dur,
        "frames": len(rows),
        "face_ratio": float(np.nanmean(face)) if len(face) else 0.0,
        "state_share": share,
        "counts": {k: counts.get(k, 0) for k in EVENT_LABELS},
        "blink_rate": counts.get("blink", 0) / minutes if minutes == minutes and minutes > 0 else float("nan"),
        "max_perclos": float(np.nanmax(_col(rows, "perclos"))) if rows else 0.0,
        "processing_fps": meta.get("processing_fps"),
        "video_fps": meta.get("fps"),
        "backend": meta.get("backend", ""),
        "video": meta.get("video", ""),
    }


def _state_bands(ax, t: np.ndarray, states: list[str]) -> None:
    if len(t) == 0:
        return
    start, cur = t[0], states[0]
    for i in range(1, len(states) + 1):
        if i == len(states) or states[i] != cur:
            end = t[i] if i < len(t) else t[-1]
            if cur != "ALERT":
                ax.axvspan(start, end, color=STATE_COLORS[cur], alpha=0.18, lw=0)
            if i < len(states):
                start, cur = t[i], states[i]


def timeline_png(rows: list[dict], dpi: int = 110) -> bytes:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    t = _col(rows, "t")
    states = [r["state"] for r in rows]
    fig, axes = plt.subplots(4, 1, figsize=(11, 8.2), sharex=True, dpi=dpi,
                             gridspec_kw={"height_ratios": [1.2, 1, 1, 0.8]})
    panels = [
        ("Eye aspect ratio", [("EAR", _col(rows, "ear"), SERIES_1, "-")],
         [("closed below", _col(rows, "ear_close_thr"), TEXT_2, "--")]),
        ("Mouth aspect ratio", [("MAR", _col(rows, "mar"), SERIES_1, "-")], []),
        ("Head pose (deg, neutral = 0)", [("yaw", _col(rows, "yaw"), SERIES_1, "-"),
                                          ("pitch", _col(rows, "pitch"), SERIES_2, "-")], []),
        ("PERCLOS", [("PERCLOS", _col(rows, "perclos") * 100, SERIES_1, "-")], []),
    ]
    state_handles = [Patch(color=STATE_COLORS[s], alpha=0.35, label=s) for s in ("DISTRACTED", "DROWSY")]
    for i, (ax, (title, series, refs)) in enumerate(zip(axes, panels)):
        _state_bands(ax, t, states)
        for name, y, c, ls in series:
            ax.plot(t, y, color=c, lw=1.6, ls=ls, label=name)
        for name, y, c, ls in refs:
            ax.plot(t, y, color=c, lw=1.0, ls=ls, label=name)
        ax.set_title(title, loc="left", fontsize=10, color=TEXT, pad=4)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.tick_params(colors=TEXT_2, labelsize=8)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(GRID)
        handles = ax.get_legend_handles_labels()[0] if len(series) + len(refs) > 1 else []
        if i == 0:
            handles = handles + state_handles  # state bands are explained once, on the first panel
        if handles:
            ax.legend(handles=handles, loc="lower right", bbox_to_anchor=(1.0, 1.0), fontsize=8, frameon=False,
                      ncol=len(handles), borderaxespad=0.2, handlelength=1.6)
    # landmarks on a face in profile can give huge EAR / MAR spikes; keep the normal range readable
    ear, mar = _col(rows, "ear"), _col(rows, "mar")
    if np.isfinite(ear).any():
        axes[0].set_ylim(0, max(0.45, 2.0 * float(np.nanmedian(ear))))
    if np.isfinite(mar).any():
        axes[1].set_ylim(0, max(1.2, 1.2 * float(np.nanpercentile(mar, 97))))
    axes[3].set_ylabel("%", color=TEXT_2, fontsize=8)
    axes[-1].set_xlabel("time (s)", color=TEXT_2, fontsize=9)
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", facecolor="white")
    plt.close(fig)
    return buf.getvalue()


def counts_png(summary: dict, dpi: int = 110) -> bytes:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    items = [(EVENT_LABELS[k], v) for k, v in summary["counts"].items()]
    fig, ax = plt.subplots(figsize=(6, 3.2), dpi=dpi)
    labels = [a for a, _ in items][::-1]
    vals = [b for _, b in items][::-1]
    ax.barh(labels, vals, color=SERIES_1, height=0.6)
    for y, v in enumerate(vals):
        ax.text(v, y, f" {v}", va="center", fontsize=8, color=TEXT)
    ax.tick_params(colors=TEXT_2, labelsize=8)
    ax.xaxis.set_visible(False)
    for side in ("top", "right", "bottom"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_color(GRID)
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", facecolor="white")
    plt.close(fig)
    return buf.getvalue()


def _b64(png: bytes) -> str:
    return "data:image/png;base64," + base64.b64encode(png).decode("ascii")


def render_html(rows: list[dict], events: list[Event], meta: dict | None = None) -> str:
    from jinja2 import Environment, select_autoescape

    from . import __version__

    s = summarize(rows, events, meta)
    tpl_text = resources.files("ddm").joinpath("templates/report.html").read_text(encoding="utf-8")
    env = Environment(autoescape=select_autoescape(default=True))
    tpl = env.from_string(tpl_text)
    return tpl.render(
        s=s, meta=meta or {}, version=__version__, labels=EVENT_LABELS, state_colors=STATE_COLORS,
        events=sorted(events, key=lambda e: e.start),
        timeline=_b64(timeline_png(rows)) if rows else None,
        counts=_b64(counts_png(s)),
    )


def build_report(rows: list[dict], events: list[Event], meta: dict | None, out_html: str | Path) -> Path:
    out = Path(out_html)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render_html(rows, events, meta), encoding="utf-8")
    return out
