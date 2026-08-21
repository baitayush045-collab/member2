"""Deterministic hand landmark normalization and feature generation."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Mapping

import numpy as np

try:
    from .landmark_extractor import LANDMARK_COUNT
except ImportError:  # Supports direct execution through src/main.py.
    from landmark_extractor import LANDMARK_COUNT


_COORDINATE_KEYS = ("x", "y", "z")


def _as_array(landmarks: Sequence[Mapping[str, float]]) -> np.ndarray:
    if len(landmarks) != LANDMARK_COUNT:
        raise ValueError(f"Expected {LANDMARK_COUNT} landmarks, received {len(landmarks)}.")
    try:
        values = np.asarray([[float(point[key]) for key in _COORDINATE_KEYS] for point in landmarks], dtype=np.float32)
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("Each landmark must contain numeric x, y, and z values.") from exc
    if not np.isfinite(values).all():
        raise ValueError("Landmark coordinates must be finite.")
    return values


def normalize_landmarks(landmarks: Sequence[Mapping[str, float]]) -> list[dict[str, float | int]]:
    """Translate to the wrist origin and divide by the farthest wrist distance."""
    coordinates = _as_array(landmarks)
    relative = coordinates - coordinates[0]
    scale = float(np.linalg.norm(relative, axis=1).max())
    if scale <= np.finfo(np.float32).eps:
        raise ValueError("Cannot normalize a hand with zero size.")
    normalized = relative / scale
    return [
        {"index": index, "x": float(point[0]), "y": float(point[1]), "z": float(point[2])}
        for index, point in enumerate(normalized)
    ]


def landmarks_to_feature_vector(landmarks: Sequence[Mapping[str, float]]) -> np.ndarray:
    """Flatten normalized landmarks into a float32 array with shape ``(63,)``."""
    coordinates = _as_array(landmarks)
    return coordinates.reshape(63).astype(np.float32, copy=False)
