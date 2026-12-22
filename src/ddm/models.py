"""Pretrained model files: download once, cache, verify by SHA-256.

Models are never committed to the repository. They are fetched on first use
into :func:`cache_dir` (override with the ``DDM_CACHE`` environment variable)
and verified against a pinned SHA-256. Sources and licenses: see SOURCES.md.
"""

from __future__ import annotations

import hashlib
import os
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ModelSpec:
    file: str
    url: str
    sha256: str


MODELS: dict[str, ModelSpec] = {
    # OpenCV Zoo YuNet face detector (MIT), ~230 KB.
    "yunet": ModelSpec(
        "face_detection_yunet_2023mar.onnx",
        "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
        "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
    ),
    # MediaPipe Face Landmarker (478 points, Apache-2.0), ~3.6 MB.
    "mediapipe": ModelSpec(
        "face_landmarker.task",
        "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
        "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff",
    ),
    # Facemark LBF 68-point model from the OpenCV GSoC 2017 project, ~54 MB.
    "lbf": ModelSpec(
        "lbfmodel.yaml",
        "https://raw.githubusercontent.com/kurnianggoro/GSOC2017/master/data/lbfmodel.yaml",
        "70dd8b1657c42d1595d6bd13d97d932877b3bed54a95d3c4733a0f740d1fd66b",
    ),
}

#: A downloader takes a URL and returns the response bytes.
Downloader = Callable[[str], bytes]


def cache_dir() -> Path:
    d = os.environ.get("DDM_CACHE")
    return Path(d) if d else Path.home() / ".cache" / "driver-drowsiness-monitor"


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _http_get(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "driver-drowsiness-monitor"})
    with urllib.request.urlopen(req, timeout=300) as resp:
        return resp.read()


def ensure_model(name: str, path: str | Path | None = None, *, downloader: Downloader = _http_get) -> Path:
    """Return a local path to model ``name``, downloading and verifying it if needed.

    If ``path`` is given it is used as-is (no hash check), so you can point to
    your own copy of a model.
    """
    if path:
        p = Path(path)
        if not p.is_file():
            raise FileNotFoundError(p)
        return p
    if name not in MODELS:
        raise KeyError(f"unknown model {name!r}; known: {sorted(MODELS)}")
    spec = MODELS[name]
    p = cache_dir() / spec.file
    if p.is_file() and sha256_file(p) == spec.sha256:
        return p
    p.parent.mkdir(parents=True, exist_ok=True)
    data = downloader(spec.url)
    if hashlib.sha256(data).hexdigest() != spec.sha256:
        raise RuntimeError(f"downloaded {spec.file} failed the SHA-256 check")
    tmp = p.with_suffix(p.suffix + ".part")
    tmp.write_bytes(data)
    tmp.replace(p)
    return p
