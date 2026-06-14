"""MediaPipe (Tasks API) + OpenCV landmark source.

This is the only module that depends on the heavy ``mediapipe`` / ``opencv``
packages. Imports are deferred to construction time so the rest of the library
(and its tests) run without a camera or those dependencies installed.

Recent MediaPipe wheels ship the **Tasks API** (``HandLandmarker``) rather than
the legacy ``mp.solutions.hands`` module, so that is what we use. It needs a
model file (``hand_landmarker.task``); :func:`ensure_model` downloads it on first
use.
"""

from __future__ import annotations

import os
import time
import urllib.request
from pathlib import Path
from typing import List, Optional

import numpy as np

from .events import HandSide
from .landmarks import NUM_LANDMARKS
from .tracker import HandObservation

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)
_DEFAULT_MODEL_PATHS = (
    os.environ.get("GESTURE_HAND_MODEL", ""),
    "models/hand_landmarker.task",
    str(Path(__file__).resolve().parent.parent / "models" / "hand_landmarker.task"),
)
_LABEL_MAP = {"Left": HandSide.LEFT, "Right": HandSide.RIGHT}


def ensure_model(path: Optional[str] = None) -> str:
    """Return a path to ``hand_landmarker.task``, downloading it if necessary."""
    if path:
        candidates = [path]
    else:
        candidates = [p for p in _DEFAULT_MODEL_PATHS if p]
    for candidate in candidates:
        if candidate and Path(candidate).exists():
            return candidate
    target = Path(path or "models/hand_landmarker.task")
    target.parent.mkdir(parents=True, exist_ok=True)
    print(f"[model] downloading hand_landmarker.task -> {target}")
    urllib.request.urlretrieve(MODEL_URL, target)  # noqa: S310 (trusted Google URL)
    return str(target)


class MediaPipeHandSource:
    """Extract :class:`HandObservation` objects from BGR frames via MediaPipe."""

    def __init__(
        self,
        max_hands: int = 2,
        min_detection_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
        model_path: Optional[str] = None,
    ) -> None:
        try:
            import cv2  # noqa: F401
            import mediapipe as mp
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision
        except ImportError as exc:  # pragma: no cover - depends on optional deps
            raise ImportError(
                "MediaPipeHandSource needs 'mediapipe' and 'opencv-python'. "
                "Install them with: pip install mediapipe opencv-python"
            ) from exc

        self._mp = mp
        model = ensure_model(model_path)
        options = vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=model),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=max_hands,
            min_hand_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )
        self._landmarker = vision.HandLandmarker.create_from_options(options)
        self._last_ts_ms = -1

    def _next_timestamp_ms(self) -> int:
        ts = int(time.monotonic() * 1000)
        if ts <= self._last_ts_ms:  # Tasks VIDEO mode needs strictly increasing ts
            ts = self._last_ts_ms + 1
        self._last_ts_ms = ts
        return ts

    def extract(self, frame_bgr) -> List[HandObservation]:
        """Run MediaPipe on one BGR frame and return per-hand observations."""
        import cv2

        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        result = self._landmarker.detect_for_video(mp_image, self._next_timestamp_ms())

        observations: List[HandObservation] = []
        hand_landmarks = getattr(result, "hand_landmarks", None) or []
        handedness = getattr(result, "handedness", None) or []
        for idx, landmarks in enumerate(hand_landmarks):
            pts = np.empty((NUM_LANDMARKS, 3), dtype=np.float64)
            for i, lm in enumerate(landmarks):
                pts[i] = (lm.x, lm.y, lm.z)

            side = HandSide.RIGHT
            score = 1.0
            if idx < len(handedness) and handedness[idx]:
                category = handedness[idx][0]
                side = _LABEL_MAP.get(category.category_name, HandSide.RIGHT)
                score = float(category.score)

            observations.append(
                HandObservation(
                    handedness=side, landmarks=pts, tracking_confidence=score
                )
            )
        return observations

    def close(self) -> None:
        self._landmarker.close()
