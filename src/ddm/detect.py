"""Face detection with OpenCV YuNet (``cv2.FaceDetectorYN``).

YuNet returns a box, a score and only 5 landmarks (eyes, nose, mouth corners),
which is not enough for the eye aspect ratio, so its box is handed to a dense
landmark model (see :mod:`ddm.landmarks`).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ._cv import cv2 as _cv2
from .models import ensure_model


@dataclass
class Face:
    box: tuple[float, float, float, float]  # x, y, w, h in pixels
    score: float
    kps: np.ndarray | None = None  # (5, 2): right eye, left eye, nose, mouth right, mouth left

    @property
    def area(self) -> float:
        return self.box[2] * self.box[3]


def largest_face(faces: list[Face]) -> Face | None:
    """The driver is assumed to be the largest face in view."""
    return max(faces, key=lambda f: f.area) if faces else None


def scale_for(shape: tuple[int, ...], max_side: int | None) -> float:
    """Downscale factor (<= 1) so the longest image side is at most ``max_side``."""
    h, w = shape[:2]
    if not max_side or max(h, w) <= max_side:
        return 1.0
    return max_side / max(h, w)


class YuNetDetector:
    """Callable: BGR image -> list of :class:`Face` (in original image coordinates).

    ``max_side`` downsizes large frames before detection, which keeps YuNet fast
    on CPU; boxes are scaled back to the original resolution.
    """

    def __init__(self, model_path: str | Path | None = None, score_thr: float = 0.6,
                 nms_thr: float = 0.3, max_side: int | None = 640):
        cv2 = _cv2()
        if not hasattr(cv2, "FaceDetectorYN"):
            raise RuntimeError("cv2.FaceDetectorYN not available; install opencv-contrib-python-headless>=4.8")
        self._cv2 = cv2
        self.max_side = max_side
        self._det = cv2.FaceDetectorYN.create(str(ensure_model("yunet", model_path)), "", (320, 320),
                                              score_thr, nms_thr, 5000)
        self._size: tuple[int, int] | None = None

    def __call__(self, img: np.ndarray) -> list[Face]:
        s = scale_for(img.shape, self.max_side)
        small = img if s == 1.0 else self._cv2.resize(img, None, fx=s, fy=s, interpolation=self._cv2.INTER_AREA)
        h, w = small.shape[:2]
        if self._size != (w, h):
            self._det.setInputSize((w, h))
            self._size = (w, h)
        _, faces = self._det.detect(small)
        if faces is None:
            return []
        out = []
        for f in faces:
            box = tuple(float(v) / s for v in f[:4])
            kps = np.asarray(f[4:14], dtype=np.float64).reshape(5, 2) / s
            out.append(Face(box=box, score=float(f[-1]), kps=kps))
        return out
