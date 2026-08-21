from types import SimpleNamespace
import unittest

from src.hand_detector import correct_mirrored_handedness
from src.landmark_extractor import HAND_LANDMARK_NAMES, extract_landmarks


def fake_landmarks():
    return SimpleNamespace(landmark=[SimpleNamespace(x=index * 0.01, y=index * 0.02, z=-index * 0.005) for index in range(21)])


class LandmarkExtractorTests(unittest.TestCase):
    def test_extracts_21_landmarks(self):
        result = extract_landmarks(fake_landmarks())
        self.assertEqual(len(result), 21)
        self.assertEqual(result[0], {"index": 0, "x": 0.0, "y": 0.0, "z": 0.0})
        self.assertEqual(result[20]["index"], 20)

    def test_landmark_names_follow_mediapipe_order(self):
        self.assertEqual(HAND_LANDMARK_NAMES[0], "WRIST")
        self.assertEqual(HAND_LANDMARK_NAMES[8], "INDEX_FINGER_TIP")
        self.assertEqual(HAND_LANDMARK_NAMES[20], "PINKY_TIP")

    def test_invalid_inputs_raise_meaningful_error(self):
        with self.assertRaises(ValueError):
            extract_landmarks(None)
        with self.assertRaises(ValueError):
            extract_landmarks([])
        with self.assertRaises(ValueError):
            extract_landmarks([SimpleNamespace(x=0, y=0) for _ in range(21)])

    def test_mirrored_handedness_is_corrected(self):
        self.assertEqual(correct_mirrored_handedness("Left"), "Right")
        self.assertEqual(correct_mirrored_handedness("Right"), "Left")
        self.assertEqual(correct_mirrored_handedness("Unknown"), "Unknown")


if __name__ == "__main__":
    unittest.main()
