"""OpenCV visualization for hand tracking diagnostics."""

from __future__ import annotations

from typing import Sequence

import cv2
import numpy as np

try:
    from .hand_detector import DetectedHand
except ImportError:  # Supports direct execution through src/main.py.
    from hand_detector import DetectedHand


HAND_CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
)


def draw_detections(frame: np.ndarray, detections: Sequence[DetectedHand]) -> np.ndarray:
    """Draw skeletons, boxes, handedness, and compact pipeline status in place."""
    height, width = frame.shape[:2]
    for detection in detections:
        points = [(int(point.x * width), int(point.y * height)) for point in detection.landmarks]
        if points:
            for start, end in HAND_CONNECTIONS:
                cv2.line(frame, points[start], points[end], (100, 220, 100), 2, cv2.LINE_AA)
            for point in points:
                cv2.circle(frame, point, 4, (255, 180, 50), -1, cv2.LINE_AA)
            x_values, y_values = zip(*points)
            cv2.rectangle(frame, (max(0, min(x_values) - 8), max(0, min(y_values) - 8)),
                          (min(width - 1, max(x_values) + 8), min(height - 1, max(y_values) + 8)),
                          (56, 180, 255), 2)
            cv2.putText(frame, f"Hand: {detection.handedness}", (max(10, min(x_values)), max(25, min(y_values) - 14)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (56, 180, 255), 2, cv2.LINE_AA)

    cv2.rectangle(frame, (15, 15), (300, 105), (20, 20, 20), -1)
    cv2.putText(frame, "SIGN LANGUAGE CV MODULE", (28, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(frame, f"Hands detected: {len(detections)}", (28, 66), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (120, 230, 140), 2, cv2.LINE_AA)
    cv2.putText(frame, "Landmarks: 21 | Features: 63", (28, 92), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (220, 220, 220), 1, cv2.LINE_AA)
    return frame
