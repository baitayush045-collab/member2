"""Optional CSV persistence for normalized hand features."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Sequence

import numpy as np


class LandmarkCsvCollector:
    """Append one normalized 63-value hand vector per save request."""

    def __init__(self, path: str | Path = "data/landmarks/landmarks.csv") -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def save(self, handedness: str, feature_vector: Sequence[float], label: str = "unlabeled") -> None:
        vector = np.asarray(feature_vector, dtype=np.float32).reshape(-1)
        if vector.size != 63:
            raise ValueError(f"Expected a 63-value feature vector, received {vector.size} values.")
        is_new = not self.path.exists() or self.path.stat().st_size == 0
        header = ["label", "handedness"] + [f"{axis}{index}" for index in range(21) for axis in ("x", "y", "z")]
        with self.path.open("a", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            if is_new:
                writer.writerow(header)
            writer.writerow([label, handedness, *vector.tolist()])
