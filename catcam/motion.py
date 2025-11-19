from __future__ import annotations

import cv2
import numpy as np

from . import config


class MotionGate:
    """Simple motion gate using background subtraction."""

    def __init__(self, history: int = 500, var_threshold: int = 16, detect_shadows: bool = False):
        self._bs = cv2.createBackgroundSubtractorMOG2(
            history=history, varThreshold=var_threshold, detectShadows=detect_shadows
        )
        self._kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))

    def moving(self, gray: np.ndarray) -> bool:
        fg = self._bs.apply(gray)
        fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, self._kernel, iterations=1)
        return (fg > 0).sum() / fg.size >= config.MOTION_MIN_PCT


__all__ = ["MotionGate"]
