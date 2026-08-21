# Sign Language CV Module

A standalone Python computer-vision pipeline for real-time hand tracking and landmark processing. This module stops at clean normalized features so it can be tested independently and later consumed by an ML component.

**The ML model is intentionally not included in this module.** There is no training, classification, prediction, API, database, frontend, authentication, or translation logic here.

## Pipeline

```text
Webcam
  -> OpenCV frame capture
  -> mirrored BGR frame
  -> RGB conversion
  -> MediaPipe Hands detection and tracking
  -> 21 landmarks per hand
  -> wrist-relative scale normalization
  -> 63-value NumPy feature vector
  -> OpenCV visualization and optional CSV save
```

## Architecture

- `src/camera.py`: reusable webcam lifecycle and frame capture.
- `src/hand_detector.py`: long-lived MediaPipe HandLandmarker detector, tracking, and handedness. It downloads the official hand model once to `data/models/hand_landmarker.task` when needed.
- `src/landmark_extractor.py`: converts MediaPipe points into plain `index/x/y/z` dictionaries.
- `src/preprocessing.py`: deterministic wrist-origin and hand-scale normalization plus feature flattening.
- `src/visualizer.py`: skeletons, boxes, handedness, and runtime status overlay.
- `src/data_collector.py`: optional append-only CSV utility for normalized vectors.
- `src/main.py`: standalone real-time application flow.
- `tests/`: webcam-free unit tests using synthetic landmarks.

## Installation

From the project root, create and activate a virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

On Windows, allow the activation script for the current PowerShell session if needed:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

## Run

Connect a webcam, then run:

```powershell
python src/main.py
```

The default configuration is in `Config` in `src/main.py`:

- camera index: `0`
- requested frame size: `1280 x 720`
- maximum hands: `2`
- detection and tracking confidence: `0.5`

On the first run, the detector downloads the MediaPipe hand-landmarker model into `data/models/`. Internet access is required only for that first download; the model file is ignored by Git.

The displayed frame is mirrored before RGB conversion and detection. Landmark coordinates therefore correspond to the mirrored view shown to the user, consistently with the display. Because MediaPipe reports handedness from the image perspective, the detector swaps `Left` and `Right` after detection so the displayed label matches the user's actual hand.

## Keyboard Controls

- `q`: quit, release the webcam, and close OpenCV windows.
- `s`: save each currently processed hand to `data/landmarks/landmarks.csv`.

Saving is optional. If `s` is pressed without a valid hand, the console reports `No hand detected - nothing saved.` Rows are unlabeled by default and are not training data.

## Landmark Indexing

MediaPipe provides 21 points in this fixed order:

| Index | Landmark | Index | Landmark |
|---:|---|---:|---|
| 0 | WRIST | 11 | MIDDLE_FINGER_DIP |
| 1 | THUMB_CMC | 12 | MIDDLE_FINGER_TIP |
| 2 | THUMB_MCP | 13 | RING_FINGER_MCP |
| 3 | THUMB_IP | 14 | RING_FINGER_PIP |
| 4 | THUMB_TIP | 15 | RING_FINGER_DIP |
| 5 | INDEX_FINGER_MCP | 16 | RING_FINGER_TIP |
| 6 | INDEX_FINGER_PIP | 17 | PINKY_MCP |
| 7 | INDEX_FINGER_DIP | 18 | PINKY_PIP |
| 8 | INDEX_FINGER_TIP | 19 | PINKY_DIP |
| 9 | MIDDLE_FINGER_MCP | 20 | PINKY_TIP |
| 10 | MIDDLE_FINGER_PIP | | |

Each point contains normalized MediaPipe `x`, `y`, and `z` coordinates.

## Normalization and Features

For every hand, the wrist (index 0) is subtracted from every point. The result is then divided by the maximum Euclidean distance from the wrist. This removes translation and makes the representation substantially less sensitive to hand size and camera distance. A zero-size hand is rejected as invalid.

`landmarks_to_feature_vector()` returns one NumPy `float32` array with shape `(63,)`, ordered as `x0, y0, z0, x1, y1, z1, ... x20, y20, z20`. Hands are normalized and represented independently; two hands are not combined.

## Tests

The tests do not require a webcam or MediaPipe:

```powershell
python -m unittest discover -s tests -v
```

They cover extraction count and ordering, vector shape, wrist origin, translation/scale invariance, missing-hand input, zero-size hands, and invalid coordinates.

## Troubleshooting

- **Unable to open webcam**: check camera permissions, close other camera applications, and try another `camera_index`.
- **Camera frame could not be read**: reconnect the camera and restart the process.
- **MediaPipe import or initialization failure**: activate the virtual environment and reinstall `requirements.txt`; use a supported Python version for the pinned package versions.
- **Model download failure**: verify internet access, or download the official `hand_landmarker.task` asset and pass its path through `Config.hand_model_path`.
- **No landmarks**: improve lighting, keep the hand inside the frame, and make sure it is visible to the camera.
- **OpenCV window does not close**: focus the OpenCV window and press `q`.

## Future ML Integration Point

The future ML layer can consume the `features` NumPy array produced in `main.py` for each hand. It is already a deterministic `(63,)` vector, with handedness available separately as metadata. A later integration can choose how to label, batch, or classify it without changing camera capture, detection, extraction, or preprocessing.
