"""Run the standalone real-time computer-vision pipeline."""

from __future__ import annotations

from dataclasses import dataclass

import cv2

if __package__ in (None, ""):  # Supports ``python src/main.py`` from the project root.
    from camera import Camera, CameraError
    from data_collector import LandmarkCsvCollector
    from hand_detector import HandDetector
    from landmark_extractor import extract_landmarks
    from preprocessing import landmarks_to_feature_vector, normalize_landmarks
    from visualizer import draw_detections
else:
    from .camera import Camera, CameraError
    from .data_collector import LandmarkCsvCollector
    from .hand_detector import HandDetector
    from .landmark_extractor import extract_landmarks
    from .preprocessing import landmarks_to_feature_vector, normalize_landmarks
    from .visualizer import draw_detections


@dataclass(frozen=True)
class Config:
    camera_index: int = 0
    frame_width: int = 1280
    frame_height: int = 720
    max_hands: int = 2
    min_detection_confidence: float = 0.5
    min_tracking_confidence: float = 0.5
    hand_model_path: str = "data/models/hand_landmarker.task"
    landmark_csv_path: str = "data/landmarks/landmarks.csv"


def run(config: Config = Config()) -> None:
    """Capture, process, visualize, and optionally save hand features."""
    collector = LandmarkCsvCollector(config.landmark_csv_path)
    previous_count = 0
    try:
        with Camera(config.camera_index, config.frame_width, config.frame_height) as camera, HandDetector(
            config.max_hands,
            config.min_detection_confidence,
            config.min_tracking_confidence,
            config.hand_model_path,
        ) as detector:
            while True:
                frame = camera.read()
                if frame is None:
                    print("Camera frame could not be read; stopping.")
                    break
                frame = cv2.flip(frame, 1)
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                detections = detector.process(rgb_frame)
                if detections and previous_count == 0:
                    print("Hand detected.")
                elif not detections and previous_count > 0:
                    print("Hand lost.")
                previous_count = len(detections)

                processed_hands = []
                for detection in detections:
                    try:
                        landmarks = extract_landmarks(detection.landmarks)
                        normalized = normalize_landmarks(landmarks)
                        features = landmarks_to_feature_vector(normalized)
                        processed_hands.append((detection, normalized, features))
                    except ValueError as exc:
                        print(f"Skipping invalid hand landmarks: {exc}")

                display = draw_detections(frame, detections)
                cv2.putText(display, "Q: quit | S: save current hand", (15, display.shape[0] - 18),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
                cv2.imshow("Sign Language CV", display)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                if key == ord("s"):
                    if not processed_hands:
                        print("No hand detected - nothing saved.")
                    else:
                        for detection, _, features in processed_hands:
                            collector.save(detection.handedness, features)
                        print(f"Saved {len(processed_hands)} hand feature vector(s) to {collector.path}.")
    except CameraError as exc:
        print(f"Camera error: {exc}")
    finally:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    run()
