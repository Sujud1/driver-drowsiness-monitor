"""Dense facial landmarks on the face found by YuNet, as a 68-point iBUG array.

Two backends, same output:

* ``mediapipe`` (default) - MediaPipe Face Landmarker (478 points) run on a
  square crop around the YuNet box; 68 of its points are mapped to the iBUG
  layout with :data:`MP_TO_68`. It tracks eyelids well, including closed eyes.
* ``lbf`` - OpenCV Facemark LBF (``cv2.face`` from opencv-contrib). Fast and
  dependency-light, but on closed eyes it tends to place an open-eye contour
  above the lid, which makes EAR unreliable (see README).

Point indices follow the iBUG 300-W convention (0-based)::

    0-16 jaw, 17-26 brows, 27-35 nose, 36-41 right eye, 42-47 left eye,
    48-59 outer lips, 60-67 inner lips

("right"/"left" are from the subject's point of view, i.e. image left = subject right.)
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


#: MediaPipe Face Mesh index for each of the 68 iBUG points.
MP_TO_68 = [
    127, 234, 93, 132, 58, 172, 136, 150, 152, 377, 365, 397, 288, 361, 323, 454, 356,  # 0-16 jaw
    70, 63, 105, 66, 107,                    # 17-21 brow (image left)
    336, 296, 334, 293, 300,                 # 22-26 brow (image right)
    168, 197, 5, 4,                          # 27-30 nose bridge, 30 = tip
    75, 97, 2, 326, 305,                     # 31-35 nostrils
    33, 160, 158, 133, 153, 144,             # 36-41 eye (image left): outer, upper x2, inner, lower x2
    362, 385, 387, 263, 373, 380,            # 42-47 eye (image right): inner, upper x2, outer, lower x2
    61, 39, 37, 0, 267, 269, 291, 405, 314, 17, 84, 181,  # 48-59 outer lips
    78, 82, 13, 312, 308, 317, 14, 87,       # 60-67 inner lips
]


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


def crop_box(box: tuple[float, float, float, float], img_shape: tuple[int, ...],
             margin: float = 1.6) -> tuple[int, int, int, int]:
    """Square crop (x0, y0, x1, y1) around a face box, ``margin`` x its larger side, clipped to the image."""
    x, y, w, h = box
    side = margin * max(w, h)
    cx, cy = x + w / 2.0, y + h / 2.0
    H, W = img_shape[:2]
    x0, y0 = int(max(0, cx - side / 2)), int(max(0, cy - side / 2))
    x1, y1 = int(min(W, cx + side / 2)), int(min(H, cy + side / 2))
    return x0, y0, x1, y1


def mp_to_68(points: np.ndarray) -> np.ndarray:
    """Pick the 68 iBUG-equivalent points out of MediaPipe's 468/478."""
    return np.asarray(points, dtype=np.float64)[MP_TO_68, :2]


class MediaPipeLandmarker:
    """Callable: (BGR image, Face) -> (68, 2) landmarks or None, via MediaPipe Face Landmarker.

    The landmarker runs on a crop around the YuNet face (``margin`` x box
    size, resized to at most ``crop_size`` px), which is faster than running it
    on the whole frame and keeps YuNet as the single face detector.
    """

    def __init__(self, model_path: str | Path | None = None, margin: float = 1.6, crop_size: int = 256,
                 with_pose: bool = True):
        try:
            import mediapipe as mp
            from mediapipe.tasks.python import BaseOptions, vision
        except ImportError as e:  # pragma: no cover - depends on the environment
            raise RuntimeError("mediapipe is not installed: pip install mediapipe (or use --landmarks lbf)") from e
        self._cv2 = _cv2()
        self._mp = mp
        self.margin, self.crop_size = margin, crop_size
        opts = vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(ensure_model("mediapipe", model_path))),
            running_mode=vision.RunningMode.IMAGE, num_faces=1,
            min_face_detection_confidence=0.3, min_face_presence_confidence=0.3,
            output_facial_transformation_matrixes=with_pose,
        )
        self._lm = vision.FaceLandmarker.create_from_options(opts)
        #: head pose of the last call, from MediaPipe's own fit of its canonical 3D face (or None)
        self.last_pose = None

    def __call__(self, img: np.ndarray, face: Face) -> np.ndarray | None:
        cv2 = self._cv2
        x0, y0, x1, y1 = crop_box(face.box, img.shape, self.margin)
        if x1 - x0 < 8 or y1 - y0 < 8:
            return None
        crop = img[y0:y1, x0:x1]
        s = min(1.0, self.crop_size / max(crop.shape[:2]))
        if s < 1.0:
            crop = cv2.resize(crop, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        rgb = np.ascontiguousarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
        res = self._lm.detect(self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb))
        self.last_pose = None
        if not res.face_landmarks:
            return None
        if res.facial_transformation_matrixes:
            from .headpose import pose_from_mediapipe_matrix

            self.last_pose = pose_from_mediapipe_matrix(res.facial_transformation_matrixes[0])
        ch, cw = crop.shape[:2]
        pts = np.array([[p.x * cw, p.y * ch] for p in res.face_landmarks[0]])
        return mp_to_68(pts) / s + np.array([x0, y0])

    def close(self) -> None:
        self._lm.close()


def make_landmarker(name: str = "mediapipe", **kw) -> Landmarker:
    if name == "mediapipe":
        return MediaPipeLandmarker(**{k: v for k, v in kw.items() if k in ("model_path", "margin", "crop_size",
                                                                           "with_pose")})
    if name == "lbf":
        return LBFLandmarker(**{k: v for k, v in kw.items() if k in ("model_path", "box_scale", "box_shift_y")})
    raise ValueError(f"unknown landmark backend {name!r} (use mediapipe or lbf)")
