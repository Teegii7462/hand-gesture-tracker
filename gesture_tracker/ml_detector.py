"""Real-time per-hand inference with a trained :class:`GestureModel`.

Holds a rolling window of frame records, classifies each full window, and emits a
:class:`GestureEvent` when the model reports ``beckon`` or ``shoo`` confidently
for a few consecutive windows. A fire is followed by a cooldown plus a required
return to ``nothing`` before the next fire, so one motion fires once and a held
pose never re-fires (Requirement R4).
"""

from __future__ import annotations

from collections import deque
from typing import Deque, Optional, Tuple

import numpy as np

from .config import DetectorConfig, DEFAULT_CONFIG
from .events import GestureEvent, GestureType, HandSide
from .features import WINDOW_SIZE, frame_record, window_features
from .model import GestureModel, LABEL_TO_GESTURE

_GESTURE_ENUM = {
    "TOWARD_ME": GestureType.TOWARD_ME,
    "TOWARD_CAMERA": GestureType.TOWARD_CAMERA,
}


class MLHandDetector:
    """Trained-model detector for a single hand."""

    def __init__(
        self,
        handedness: HandSide,
        hand_index: int,
        model: GestureModel,
        config: DetectorConfig = DEFAULT_CONFIG,
    ) -> None:
        self.handedness = handedness
        self.hand_index = hand_index
        self.model = model
        self.config = config
        self.last_flexion: float = 0.0
        self.last_label: str = "nothing"
        self.reset()

    def reset(self) -> None:
        self._poses: Deque[np.ndarray] = deque(maxlen=WINDOW_SIZE)
        self._wrists: Deque[np.ndarray] = deque(maxlen=WINDOW_SIZE)
        self._streak_label: Optional[str] = None
        self._streak = 0
        self._cooldown_until = float("-inf")
        self._need_idle = False

    def update(self, t: float, landmarks) -> Optional[GestureEvent]:
        pose, wrist = frame_record(landmarks, self.handedness)
        self.last_flexion = float(pose[4])  # mean_curl component
        self._poses.append(pose)
        self._wrists.append(wrist)
        if len(self._poses) < WINDOW_SIZE:
            return None

        feats = window_features(np.array(self._poses), np.array(self._wrists))
        label, prob = self.model.predict(feats)
        self.last_label = label

        cfg = self.config
        firing = label in LABEL_TO_GESTURE and prob >= cfg.ml_confidence_threshold

        if not firing:
            # an idle / low-confidence window: the hand has "returned to neutral"
            self._need_idle = False
            self._streak = 0
            self._streak_label = None
            return None

        if label == self._streak_label:
            self._streak += 1
        else:
            self._streak_label = label
            self._streak = 1

        blocked = (t < self._cooldown_until) or self._need_idle
        if blocked or self._streak < cfg.ml_consecutive:
            return None

        # fire
        self._cooldown_until = t + cfg.ml_cooldown_seconds
        self._need_idle = True
        self._streak = 0
        gtype = _GESTURE_ENUM[LABEL_TO_GESTURE[label]]
        return GestureEvent(
            type=gtype,
            confidence=float(prob),
            handedness=self.handedness,
            hand_index=self.hand_index,
            timestamp=t,
        )
