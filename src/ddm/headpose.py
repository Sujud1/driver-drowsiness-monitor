"""Head pose (yaw / pitch / roll).

Two estimators, same output and sign convention:

* MediaPipe backend (default): the Face Landmarker's facial transformation
  matrix, i.e. its own fit of a dense canonical 3D face. Stable for frontal
  faces and large turns (:func:`pose_from_mediapipe_matrix`).
* Any backend (used for ``lbf``): ``cv2.solvePnP`` on 6 landmarks, below.
  With only 6 points a near-frontal face has two almost equally good mirror
  solutions (yaw ~ +-25 deg), so this is noticeably less stable.

For solvePnP, a generic 3D face (millimetres, nose tip at the origin) is fitted to the
2D landmarks with an approximate pinhole camera (focal length = image width,
principal point = image centre, no distortion), which is accurate enough for
"is the driver looking at the road" decisions.

Model coordinates use the OpenCV camera convention: x to the image right,
y down, z away from the camera. Angles are in degrees:

* **yaw**   > 0: head turned towards the image right (the subject's left)
* **pitch** > 0: head tilted up; < 0: looking down (e.g. at a phone in the lap)
* **roll**  > 0: head tilted clockwise in the image

:class:`PoseCalibrator` subtracts the driver's neutral pose, measured over the
first seconds, so a laptop camera that is off-centre does not read as "looking
away".
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ._cv import cv2 as _cv2

#: landmark index -> 3D model point (mm)
POSE_LANDMARKS = [30, 8, 36, 45, 48, 54]
MODEL_POINTS = np.array([
    [0.0, 0.0, 0.0],          # 30 nose tip
    [0.0, 330.0, 65.0],       # 8  chin
    [-225.0, -170.0, 135.0],  # 36 outer corner of the eye on the image left
    [225.0, -170.0, 135.0],   # 45 outer corner of the eye on the image right
    [-150.0, 150.0, 125.0],   # 48 mouth corner, image left
    [150.0, 150.0, 125.0],    # 54 mouth corner, image right
])


@dataclass
class Pose:
    yaw: float
    pitch: float
    roll: float


#: MediaPipe's metric space is x right, y up, z towards the viewer; ours is x right, y down, z away.
_MP_TO_CV = np.diag([1.0, -1.0, -1.0])


def pose_from_mediapipe_matrix(matrix) -> Pose:
    """Pose from a MediaPipe facial transformation matrix (4x4), in this module's convention."""
    R = np.asarray(matrix, dtype=np.float64)[:3, :3]
    return euler_from_matrix(_MP_TO_CV @ R @ _MP_TO_CV)


def camera_matrix(width: int, height: int) -> np.ndarray:
    f = float(width)
    return np.array([[f, 0, width / 2.0], [0, f, height / 2.0], [0, 0, 1]], dtype=np.float64)


def rotation_matrix(yaw: float, pitch: float, roll: float) -> np.ndarray:
    """R = Rz(roll) @ Ry(yaw) @ Rx(pitch), angles in degrees, in our sign convention."""
    y, p, r = np.deg2rad([yaw, -pitch, roll])
    Rx = np.array([[1, 0, 0], [0, math.cos(p), -math.sin(p)], [0, math.sin(p), math.cos(p)]])
    Ry = np.array([[math.cos(y), 0, -math.sin(y)], [0, 1, 0], [math.sin(y), 0, math.cos(y)]])
    Rz = np.array([[math.cos(r), -math.sin(r), 0], [math.sin(r), math.cos(r), 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def euler_from_matrix(R: np.ndarray) -> Pose:
    """Inverse of :func:`rotation_matrix` (valid for |yaw| < 90 degrees)."""
    yaw = math.degrees(math.asin(max(-1.0, min(1.0, R[2, 0]))))
    pitch = -math.degrees(math.atan2(R[2, 1], R[2, 2]))
    roll = math.degrees(math.atan2(R[1, 0], R[0, 0]))
    return Pose(yaw, pitch, roll)


class HeadPoseEstimator:
    """Callable: (68 landmarks, image shape) -> :class:`Pose` or None.

    The previous solution is used as the initial guess, which keeps the
    iterative PnP stable from frame to frame.
    """

    def __init__(self):
        self._cv2 = _cv2()
        self._rvec: np.ndarray | None = None
        self._tvec: np.ndarray | None = None

    def reset(self) -> None:
        self._rvec = self._tvec = None

    def __call__(self, pts: np.ndarray, img_shape: tuple[int, ...]) -> Pose | None:
        cv2 = self._cv2
        h, w = img_shape[:2]
        img_pts = np.asarray(pts, dtype=np.float64)[POSE_LANDMARKS].reshape(-1, 1, 2)
        K = camera_matrix(w, h)
        dist = np.zeros(4)
        if self._rvec is None:
            # start from a frontal face ~60 cm in front of the camera
            rvec, tvec = np.zeros((3, 1)), np.array([[0.0], [0.0], [600.0]])
        else:
            rvec, tvec = self._rvec.copy(), self._tvec.copy()
        ok, rvec, tvec = cv2.solvePnP(MODEL_POINTS, img_pts, K, dist, rvec, tvec,
                                      useExtrinsicGuess=True, flags=cv2.SOLVEPNP_ITERATIVE)
        if not ok or tvec[2, 0] <= 0:
            self.reset()
            return None
        self._rvec, self._tvec = rvec, tvec
        R, _ = cv2.Rodrigues(rvec)
        return euler_from_matrix(R)


class PoseCalibrator:
    """Learns the neutral head pose over the first ``duration`` seconds with a face.

    The neutral pose is the median, which ignores short glances during
    calibration. While calibrating, the running median so far is subtracted,
    so the output has no jump when calibration ends.
    """

    def __init__(self, duration: float = 3.0, enabled: bool = True):
        self.duration, self.enabled = duration, enabled
        self._samples: list[tuple[float, float]] = []
        self._t0: float | None = None
        self.offset: tuple[float, float] | None = None if enabled else (0.0, 0.0)

    @property
    def calibrated(self) -> bool:
        return self.offset is not None

    def update(self, t: float, pose: Pose | None) -> Pose | None:
        if pose is None:
            return None
        if self.offset is None:
            if self._t0 is None:
                self._t0 = t
            self._samples.append((pose.yaw, pose.pitch))
            arr = np.array(self._samples)
            running = (float(np.median(arr[:, 0])), float(np.median(arr[:, 1])))
            if t - self._t0 >= self.duration:
                self.offset = running
            return Pose(pose.yaw - running[0], pose.pitch - running[1], pose.roll)
        return Pose(pose.yaw - self.offset[0], pose.pitch - self.offset[1], pose.roll)
