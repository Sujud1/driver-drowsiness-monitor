"""Configuration: dataclasses filled from TOML (``src/ddm/default.toml`` + optional user file)."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, field, fields, is_dataclass
from importlib import resources
from pathlib import Path
from typing import Any


@dataclass
class DetectorCfg:
    score_threshold: float = 0.6
    max_side: int = 640


@dataclass
class LandmarksCfg:
    backend: str = "mediapipe"
    crop_margin: float = 1.6
    crop_size: int = 256
    box_scale: float = 1.0
    box_shift_y: float = 0.0
    box_smoothing: float = 0.5


@dataclass
class EyesCfg:
    smoothing_frames: int = 3
    combine: str = "max"
    adaptive: bool = True
    close_ratio: float = 0.75
    open_ratio: float = 0.85
    close_threshold: float = 0.20
    open_threshold: float = 0.23
    baseline_window: float = 30.0
    baseline_percentile: float = 80.0
    baseline_warmup: float = 1.0
    min_blink: float = 0.04
    max_blink: float = 0.5


@dataclass
class PerclosCfg:
    window: float = 60.0
    threshold: float = 0.15
    min_observed: float = 20.0
    closed_ratio: float = 0.3


@dataclass
class MouthCfg:
    open_threshold: float = 0.5
    close_threshold: float = 0.4
    min_yawn: float = 1.5


@dataclass
class HeadPoseCfg:
    method: str = "auto"
    calibrate_seconds: float = 3.0
    yaw_limit: float = 30.0
    pitch_down_limit: float = 20.0
    pitch_up_limit: float = 25.0
    min_event: float = 0.5
    max_gap: float = 0.5


@dataclass
class StateCfg:
    eyes_closed_seconds: float = 1.5
    yawn_count: int = 3
    yawn_window: float = 120.0
    look_away_seconds: float = 2.0
    no_face_seconds: float = 2.0
    recover_seconds: float = 1.5


@dataclass
class AlertCfg:
    enabled: bool = True
    frequency: int = 880
    duration_ms: int = 300
    cooldown: float = 2.0


@dataclass
class Config:
    detector: DetectorCfg = field(default_factory=DetectorCfg)
    landmarks: LandmarksCfg = field(default_factory=LandmarksCfg)
    eyes: EyesCfg = field(default_factory=EyesCfg)
    perclos: PerclosCfg = field(default_factory=PerclosCfg)
    mouth: MouthCfg = field(default_factory=MouthCfg)
    headpose: HeadPoseCfg = field(default_factory=HeadPoseCfg)
    state: StateCfg = field(default_factory=StateCfg)
    alert: AlertCfg = field(default_factory=AlertCfg)


def default_toml() -> str:
    return resources.files("ddm").joinpath("default.toml").read_text(encoding="utf-8")


def _apply(obj: Any, data: dict, where: str) -> None:
    known = {f.name: f for f in fields(obj)}
    for key, value in data.items():
        if key not in known:
            raise ValueError(f"unknown config key {where + key!r}")
        current = getattr(obj, key)
        if is_dataclass(current):
            if not isinstance(value, dict):
                raise ValueError(f"config section {where + key!r} must be a table")
            _apply(current, value, f"{where}{key}.")
        else:
            if isinstance(current, str):
                if not isinstance(value, str):
                    raise ValueError(f"config key {where + key!r} has the wrong type: {value!r}")
                setattr(obj, key, value)
                continue
            if isinstance(current, bool) != isinstance(value, bool) or not isinstance(value, (int, float, bool)):
                raise ValueError(f"config key {where + key!r} has the wrong type: {value!r}")
            setattr(obj, key, type(current)(value))


def from_dict(data: dict) -> Config:
    cfg = Config()
    _apply(cfg, data, "")
    return cfg


def load_config(path: str | Path | None = None) -> Config:
    """Packaged defaults, overridden by the TOML file at ``path`` (if given)."""
    cfg = from_dict(tomllib.loads(default_toml()))
    if path:
        with open(path, "rb") as f:
            _apply(cfg, tomllib.load(f), "")
    return cfg
