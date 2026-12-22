"""Dense 68-point facial landmarks with OpenCV Facemark LBF (``cv2.face``, from opencv-contrib).

Point indices follow the iBUG 300-W convention (0-based)::

    0-16 jaw, 17-26 brows, 27-35 nose, 36-41 right eye, 42-47 left eye,
    48-59 outer lips, 60-67 inner lips

(“right”/“left” are from the subject's point of view, i.e. image left = subject right.)
"""

from __future__ import annotations

from pathlib import Path
from typing import Protocol

import numpy as np

from ._cv import cv2 as _cv2
from .detect import Face
from .models import ensure_model

RIGHT_EYE = list(range(36, 42))
LEFT_EYE = list(range(42, 48))
INNER_MOUTH = list(range(60, 68))
OUTER_MOUTH = list(range(48, 60))


class Landmarker(Protocol):
    def __call__(self, img: np.ndarray, face: Face) -> np.ndarray | None:
        """Return a (68, 2) float array in image coordinates, or None."""


def lbf_box(box: tuple[float, float, float, float], img_shape: tuple[int, ...],
            scale: float = 1.0, shift_y: float = 0.0) -> tuple[int, int, int, int]:
    """Convert a YuNet box into the square box Facemark LBF expects.

    LBF was trained on square Haar-style face boxes, while YuNet boxes are
    tighter and taller than wide. The box is made square around the YuNet
    centre (side = ``scale`` * max(w, h)), moved down by ``shift_y`` * side and
    clipped to the image.
    """
    x, y, w, h = box
    side = scale * max(w, h)
    cx, cy = x + w / 2.0, y + h / 2.0 + shift_y * side
    H, W = img_shape[:2]
    x0 = max(0.0, cx - side / 2.0)
    y0 = max(0.0, cy - side / 2.0)
    x1 = min(float(W), cx + side / 2.0)
    y1 = min(float(H), cy + side / 2.0)
    return int(round(x0)), int(round(y0)), max(1, int(round(x1 - x0))), max(1, int(round(y1 - y0)))


class LBFLandmarker:
    """Callable: (BGR image, Face) -> (68, 2) landmarks or None."""

    def __init__(self, model_path: str | Path | None = None, box_scale: float = 1.0, box_shift_y: float = 0.0):
        cv2 = _cv2()
        if not hasattr(cv2, "face"):
            raise RuntimeError("cv2.face missing: install opencv-contrib-python-headless "
                               "(and uninstall opencv-python / opencv-python-headless)")
        self._cv2 = cv2
        self.box_scale = box_scale
        self.box_shift_y = box_shift_y
        self._fm = cv2.face.createFacemarkLBF()
        self._fm.loadModel(str(ensure_model("lbf", model_path)))

    def __call__(self, img: np.ndarray, face: Face) -> np.ndarray | None:
        gray = img if img.ndim == 2 else self._cv2.cvtColor(img, self._cv2.COLOR_BGR2GRAY)
        box = lbf_box(face.box, img.shape, self.box_scale, self.box_shift_y)
        ok, pts = self._fm.fit(gray, np.array([box], dtype=np.int32))
        if not ok or len(pts) == 0:
            return None
        return np.asarray(pts[0], dtype=np.float64).reshape(-1, 2)
