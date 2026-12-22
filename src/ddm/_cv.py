"""Lazy, quiet OpenCV import (and quiet MediaPipe / TFLite logging)."""

from __future__ import annotations

import os

os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")


def cv2():
    import cv2 as _cv2

    try:  # silence OpenCV's backend chatter
        _cv2.utils.logging.setLogLevel(_cv2.utils.logging.LOG_LEVEL_ERROR)
    except AttributeError:
        pass
    return _cv2
