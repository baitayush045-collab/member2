import unittest

import numpy as np

from src.preprocessing import landmarks_to_feature_vector, normalize_landmarks


def base_landmarks():
    return [{"index": index, "x": 10.0 + index * 0.01, "y": 20.0 + index * 0.02, "z": 2.0 - index * 0.005} for index in range(21)]


class PreprocessingTests(unittest.TestCase):
    def test_wrist_is_normalization_origin(self):
        normalized = normalize_landmarks(base_landmarks())
        self.assertAlmostEqual(normalized[0]["x"], 0.0)
        self.assertAlmostEqual(normalized[0]["y"], 0.0)
        self.assertAlmostEqual(normalized[0]["z"], 0.0)

    def test_feature_vector_has_63_values(self):
        vector = landmarks_to_feature_vector(normalize_landmarks(base_landmarks()))
        self.assertEqual(vector.shape, (63,))
        self.assertEqual(vector.dtype, np.float32)

    def test_translation_and_scale_do_not_change_normalized_shape(self):
        original = np.array([[point[axis] for axis in ("x", "y", "z")] for point in base_landmarks()])
        transformed = (original * 4.5) + np.array([100.0, -50.0, 8.0])
        transformed_landmarks = [
            {"index": index, "x": row[0], "y": row[1], "z": row[2]}
            for index, row in enumerate(transformed)
        ]
        first = landmarks_to_feature_vector(normalize_landmarks(base_landmarks()))
        second = landmarks_to_feature_vector(normalize_landmarks(transformed_landmarks))
        np.testing.assert_allclose(first, second, rtol=1e-5, atol=1e-5)

    def test_invalid_and_missing_hand_data_raise_without_crashing_process(self):
        with self.assertRaises(ValueError):
            normalize_landmarks([])
        with self.assertRaises(ValueError):
            normalize_landmarks([{"index": index, "x": 0, "y": 0, "z": 0} for index in range(21)])
        with self.assertRaises(ValueError):
            landmarks_to_feature_vector([{"index": 0, "x": float("nan"), "y": 0, "z": 0}] * 21)


if __name__ == "__main__":
    unittest.main()
