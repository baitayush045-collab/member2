"""MediaPipe hand detection and tracking."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional
from urllib.request import urlretrieve

import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


DEFAULT_MODEL_PATH = Path("data/models/hand_landmarker.task")
MODEL_URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"


def correct_mirrored_handedness(handedness: str) -> str:
    """Convert MediaPipe's label to the user's left/right mirror-view label."""
    if handedness == "Left":
        return "Right"
    if handedness == "Right":
        return "Left"
    return handedness


@dataclass(frozen=True)
class DetectedHand:
    """The raw MediaPipe landmarks and optional handedness metadata."""

    landmarks: Any
    handedness: str = "Unknown"
    handedness_score: Optional[float] = None


class HandDetector:
    """Long-lived MediaPipe Hands detector for real-time frames."""

    def __init__(
        self,
        max_num_hands: int = 2,
        min_detection_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
        model_path: str | Path = DEFAULT_MODEL_PATH,
    ) -> None:
        if not 1 <= max_num_hands <= 2:
            raise ValueError("max_num_hands must be between 1 and 2.")
        model_path = Path(model_path)
        try:
            if not model_path.exists():
                model_path.parent.mkdir(parents=True, exist_ok=True)
                print("Downloading MediaPipe hand model...")
                urlretrieve(MODEL_URL, model_path)
            options = vision.HandLandmarkerOptions(
                base_options=python.BaseOptions(model_asset_path=str(model_path)),
                running_mode=vision.RunningMode.VIDEO,
                num_hands=max_num_hands,
                min_hand_detection_confidence=min_detection_confidence,
                min_hand_presence_confidence=min_detection_confidence,
                min_tracking_confidence=min_tracking_confidence,
            )
            self._hands = vision.HandLandmarker.create_from_options(options)
        except Exception as exc:
            raise RuntimeError(f"MediaPipe hand detector initialization failed: {exc}") from exc
        print("MediaPipe initialized.")
        self._timestamp_ms = 0

    def process(self, rgb_frame: Any) -> list[DetectedHand]:
        """Process one RGB frame and return each detected hand."""
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        result = self._hands.detect_for_video(image, self._timestamp_ms)
        self._timestamp_ms += 33
        landmark_lists = result.hand_landmarks or []
        handedness_lists = result.handedness or []
        detections: list[DetectedHand] = []
        for index, landmarks in enumerate(landmark_lists):
            classification = handedness_lists[index][0] if index < len(handedness_lists) else None
            detections.append(
                DetectedHand(
                    landmarks=landmarks,
                    handedness=correct_mirrored_handedness(
                        (classification.category_name or classification.display_name or "Unknown")
                        if classification
                        else "Unknown"
                    ),
                    handedness_score=classification.score if classification else None,
                )
            )
        return detections

    def close(self) -> None:
        """Release MediaPipe resources."""
        self._hands.close()

    def __enter__(self) -> "HandDetector":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
