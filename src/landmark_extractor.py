"""Conversion of MediaPipe hand landmarks into plain Python data."""

from __future__ import annotations

from enum import IntEnum
from typing import Any


class HandLandmarkIndex(IntEnum):
    WRIST = 0
    THUMB_CMC = 1
    THUMB_MCP = 2
    THUMB_IP = 3
    THUMB_TIP = 4
    INDEX_FINGER_MCP = 5
    INDEX_FINGER_PIP = 6
    INDEX_FINGER_DIP = 7
    INDEX_FINGER_TIP = 8
    MIDDLE_FINGER_MCP = 9
    MIDDLE_FINGER_PIP = 10
    MIDDLE_FINGER_DIP = 11
    MIDDLE_FINGER_TIP = 12
    RING_FINGER_MCP = 13
    RING_FINGER_PIP = 14
    RING_FINGER_DIP = 15
    RING_FINGER_TIP = 16
    PINKY_MCP = 17
    PINKY_PIP = 18
    PINKY_DIP = 19
    PINKY_TIP = 20


HAND_LANDMARK_NAMES = tuple(member.name for member in HandLandmarkIndex)
LANDMARK_COUNT = 21


def extract_landmarks(media_pipe_landmarks: Any) -> list[dict[str, float | int]]:
    """Return exactly 21 ``index/x/y/z`` dictionaries from MediaPipe data."""
    if media_pipe_landmarks is None:
        raise ValueError("Landmark input cannot be None.")
    points = getattr(media_pipe_landmarks, "landmark", media_pipe_landmarks)
    try:
        points = list(points)
    except TypeError as exc:
        raise ValueError("Landmark input must be an iterable of points.") from exc
    if len(points) != LANDMARK_COUNT:
        raise ValueError(f"Expected {LANDMARK_COUNT} landmarks, received {len(points)}.")

    extracted: list[dict[str, float | int]] = []
    for index, point in enumerate(points):
        try:
            extracted.append({"index": index, "x": float(point.x), "y": float(point.y), "z": float(point.z)})
        except (AttributeError, TypeError, ValueError) as exc:
            raise ValueError(f"Invalid landmark at index {index}.") from exc
    return extracted
