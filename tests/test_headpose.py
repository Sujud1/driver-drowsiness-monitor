import cv2
import numpy as np
import pytest

from ddm.headpose import (MODEL_POINTS, POSE_LANDMARKS, HeadPoseEstimator, Pose, PoseCalibrator,
                          camera_matrix, euler_from_matrix, rotation_matrix)

W, H = 640, 480


def project(yaw, pitch, roll, dist=600.0, offset=(0.0, 0.0)):
    R = rotation_matrix(yaw, pitch, roll)
    rvec, _ = cv2.Rodrigues(R)
    tvec = np.array([[offset[0]], [offset[1]], [dist]])
    img, _ = cv2.projectPoints(MODEL_POINTS, rvec, tvec, camera_matrix(W, H), np.zeros(4))
    pts = np.zeros((68, 2))
    pts[POSE_LANDMARKS] = img.reshape(-1, 2)
    return pts


@pytest.mark.parametrize("yaw,pitch,roll", [(0, 0, 0), (30, 0, 0), (-40, 0, 0), (0, 20, 0), (0, -25, 0),
                                            (15, -10, 5), (-20, 15, -10)])
def test_matrix_roundtrip(yaw, pitch, roll):
    p = euler_from_matrix(rotation_matrix(yaw, pitch, roll))
    assert (p.yaw, p.pitch, p.roll) == pytest.approx((yaw, pitch, roll), abs=1e-6)


@pytest.mark.parametrize("yaw,pitch", [(0, 0), (30, 0), (-35, 0), (0, 20), (0, -25), (20, -15)])
def test_solvepnp_recovers_angles(yaw, pitch):
    p = HeadPoseEstimator()(project(yaw, pitch, 0), (H, W))
    assert p.yaw == pytest.approx(yaw, abs=2) and p.pitch == pytest.approx(pitch, abs=2)


def test_sign_conventions():
    front = project(0, 0, 0)
    right = project(30, 0, 0)
    down = project(0, -20, 0)
    def nose_rel(p):  # nose tip relative to the midpoint of the outer eye corners
        return p[30] - (p[36] + p[45]) / 2

    # the nose moves towards the image right when yaw > 0, and down when pitch < 0
    assert nose_rel(right)[0] > nose_rel(front)[0] + 10
    assert nose_rel(down)[1] > nose_rel(front)[1] + 10


def test_tracking_across_frames():
    est = HeadPoseEstimator()
    for yaw in range(0, 45, 5):
        p = est(project(yaw, 0, 0), (H, W))
        assert p.yaw == pytest.approx(yaw, abs=2)
    est.reset()
    assert est(project(-10, 5, 0), (H, W)).yaw == pytest.approx(-10, abs=2)


def test_calibrator_removes_offset():
    cal = PoseCalibrator(duration=1.0)
    assert cal.update(0.0, Pose(12.0, -8.0, 1.0)).yaw == pytest.approx(0.0)  # running median during calibration
    for i in range(1, 15):
        out = cal.update(i * 0.1, Pose(12.0, -8.0, 1.0))
    assert cal.calibrated and cal.offset == pytest.approx((12.0, -8.0))
    assert out.yaw == pytest.approx(0.0)
    p = cal.update(2.0, Pose(42.0, -8.0, 0.0))
    assert p.yaw == pytest.approx(30.0) and p.pitch == pytest.approx(0.0)
    assert cal.update(2.1, None) is None


def test_calibrator_disabled():
    cal = PoseCalibrator(enabled=False)
    assert cal.calibrated
    assert cal.update(0.0, Pose(10, 5, 0)).yaw == 10


def test_pose_from_mediapipe_matrix():
    from ddm.headpose import pose_from_mediapipe_matrix

    S = np.diag([1.0, -1.0, -1.0])
    for yaw, pitch, roll in [(0, 0, 0), (-60, 10, 0), (20, -30, 5)]:
        M = np.eye(4)
        M[:3, :3] = S @ rotation_matrix(yaw, pitch, roll) @ S  # MediaPipe axes
        p = pose_from_mediapipe_matrix(M)
        assert (p.yaw, p.pitch, p.roll) == pytest.approx((yaw, pitch, roll), abs=1e-6)
