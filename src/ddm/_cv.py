"""Lazy, quiet OpenCV import."""

from __future__ import annotations


def cv2():
    import cv2 as _cv2

    try:  # silence OpenCV's backend chatter
        _cv2.utils.logging.setLogLevel(_cv2.utils.logging.LOG_LEVEL_ERROR)
    except AttributeError:
        pass
    return _cv2
