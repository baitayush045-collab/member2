"""Reusable OpenCV webcam capture."""

from __future__ import annotations

from typing import Optional

import cv2
import numpy as np


class CameraError(RuntimeError):
    """Raised when the webcam cannot be opened or used."""


class Camera:
    """Open and read frames from a webcam."""

    def __init__(self, index: int = 0, width: int = 1280, height: int = 720) -> None:
        self.index = index
        self.width = width
        self.height = height
        self.capture: Optional[cv2.VideoCapture] = None

    def open(self) -> None:
        """Open the camera and request the configured frame size."""
        capture = cv2.VideoCapture(self.index)
        if not capture.isOpened():
            capture.release()
            raise CameraError(f"Unable to open webcam at index {self.index}.")
        capture.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        self.capture = capture
        print(f"Camera initialized (index {self.index}).")

    def read(self) -> Optional[np.ndarray]:
        """Return the next BGR frame, or None if the camera read fails."""
        if self.capture is None:
            raise CameraError("Camera is not open.")
        success, frame = self.capture.read()
        if not success or frame is None:
            return None
        return frame

    def release(self) -> None:
        """Release the camera if it is open."""
        if self.capture is not None:
            self.capture.release()
            self.capture = None
            print("Camera released.")

    def __enter__(self) -> "Camera":
        self.open()
        return self

    def __exit__(self, *_: object) -> None:
        self.release()
