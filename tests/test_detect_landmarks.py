import numpy as np
import pytest

from ddm.detect import Face, largest_face, scale_for
from ddm.landmarks import lbf_box

from .conftest import requires_models


def test_largest_face():
    small = Face((0, 0, 10, 10), 0.9)
    big = Face((50, 50, 40, 60), 0.7)
    assert largest_face([small, big]) is big
    assert largest_face([]) is None


@pytest.mark.parametrize("shape,max_side,expected", [
    ((480, 640, 3), 640, 1.0),
    ((720, 1280, 3), 640, 0.5),
    ((1280, 720, 3), 640, 0.5),
    ((720, 1280, 3), None, 1.0),
])
def test_scale_for(shape, max_side, expected):
    assert scale_for(shape, max_side) == pytest.approx(expected)


def test_lbf_box_square_and_centred():
    x, y, w, h = lbf_box((100, 100, 80, 120), (480, 640))
    assert w == h == 120
    assert x + w / 2 == pytest.approx(140, abs=1)
    assert y + h / 2 == pytest.approx(160, abs=1)


def test_lbf_box_scale_shift_and_clip():
    x, y, w, h = lbf_box((100, 100, 100, 100), (480, 640), scale=1.2, shift_y=0.1)
    assert w == h == 120
    assert y + h / 2 == pytest.approx(150 + 12, abs=1)
    # box at the image corner gets clipped
    x, y, w, h = lbf_box((-20, -20, 60, 60), (100, 100))
    assert x == 0 and y == 0 and w > 0 and h > 0


@requires_models
def test_detector_and_landmarker_on_blank_image():
    from ddm.detect import YuNetDetector
    from ddm.landmarks import LBFLandmarker

    img = np.full((240, 320, 3), 128, np.uint8)
    assert YuNetDetector()(img) == []
    # LBF always returns a shape for a given box, even without a face
    pts = LBFLandmarker()(img, Face((100, 60, 120, 120), 1.0))
    assert pts is None or pts.shape == (68, 2)


def test_mp_to_68_mapping():
    from ddm.landmarks import MP_TO_68, mp_to_68

    assert len(MP_TO_68) == 68 and len(set(MP_TO_68)) == 68
    assert all(0 <= i < 468 for i in MP_TO_68)
    pts = np.arange(478 * 3, dtype=float).reshape(478, 3)
    out = mp_to_68(pts)
    assert out.shape == (68, 2)
    assert tuple(out[36]) == tuple(pts[33, :2])  # outer corner of the image-left eye


def test_crop_box():
    from ddm.landmarks import crop_box

    assert crop_box((100, 100, 100, 100), (480, 640), margin=1.6) == (70, 70, 230, 230)
    x0, y0, x1, y1 = crop_box((600, 400, 100, 100), (480, 640))
    assert x1 == 640 and y1 == 480 and x0 < 600


def test_make_landmarker_unknown():
    from ddm.landmarks import make_landmarker

    with pytest.raises(ValueError):
        make_landmarker("dlib")


@requires_models
def test_mediapipe_on_blank_image():
    from ddm.landmarks import make_landmarker

    lm = make_landmarker("mediapipe")
    img = np.full((240, 320, 3), 128, np.uint8)
    assert lm(img, Face((100, 60, 120, 120), 1.0)) is None
    assert lm(img, Face((0, 0, 2, 2), 1.0)) is None  # crop too small
    lm.close()
