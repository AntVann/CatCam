from __future__ import annotations

import time
from typing import Iterator, Tuple

import cv2
import numpy as np
from picamera2 import Picamera2

from . import config


def init_camera() -> Picamera2:
    picam2 = Picamera2()
    picam2.configure(picam2.create_video_configuration(main={"size": config.MAIN_SIZE}))
    picam2.start()
    picam2.set_controls({"AwbEnable": True, "AwbMode": 0})
    time.sleep(2.0)
    return picam2


def frame_stream(cam: Picamera2) -> Iterator[Tuple[np.ndarray, np.ndarray]]:
    while True:
        rgb = cam.capture_array()
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        lores = cv2.resize(bgr, config.LORES_SIZE, interpolation=cv2.INTER_AREA)
        yield bgr, lores


__all__ = ["init_camera", "frame_stream"]
