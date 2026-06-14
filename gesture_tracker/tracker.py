"""Multi-hand orchestration: the public :class:`GestureTracker`.

The tracker keeps one :class:`HandGestureDetector` per hand identity (keyed by
handedness so identity is stable even if the source reorders hands), tracks up
to two hands independently (R1, R5), exposes a polling core
(:meth:`process_landmarks` / :meth:`process_frame`, R7) and a callback layer
(:meth:`on_gesture`, R8).
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np

from .config import DetectorConfig, DEFAULT_CONFIG
from .detector import HandGestureDetector
from .events import FrameResult, GestureEvent, HandResult, HandSide
from .model import GestureModel

GestureCallback = Callable[[GestureEvent], None]


@dataclass(frozen=True)
class HandObservation:
    """One hand extracted from a frame, handed to :meth:`process_landmarks`."""

    handedness: HandSide
    landmarks: np.ndarray  # shape (21, 3)
    tracking_confidence: float = 1.0


class GestureTracker:
    """Detects beckon/shoo gestures across up to ``max_hands`` hands."""

    def __init__(
        self,
        config: DetectorConfig = DEFAULT_CONFIG,
        max_hands: int = 1,
        reset_gap_seconds: float = 0.4,
        source: Optional[object] = None,
        model: Optional[GestureModel] = None,
    ) -> None:
        if max_hands < 1:
            raise ValueError("max_hands must be >= 1")
        self.config = config
        self.max_hands = max_hands
        self.reset_gap_seconds = reset_gap_seconds
        self._source = source  # lazily created MediaPipe source for process_frame
        # When a trained model is supplied, the ML detector is used per hand;
        # otherwise the heuristic detector is the fallback (Requirement E7).
        self.model = model if (model is not None and model.is_trained) else None
        self._callbacks: List[GestureCallback] = []
        # Values are HandGestureDetector or MLHandDetector (same duck-typed API:
        # .update(t, landmarks) -> Optional[GestureEvent], .reset(), .last_flexion).
        self._detectors: Dict[str, object] = {}
        self._last_seen: Dict[str, float] = {}
        self._index_registry: Dict[str, int] = {}
        self._next_index: int = 0

    # -- subscription (R8) ----------------------------------------------------
    def on_gesture(self, callback: GestureCallback) -> GestureCallback:
        """Register a handler invoked once per fired gesture. Returns the callback
        so it can be used as a decorator."""
        if not callable(callback):
            raise TypeError("callback must be callable")
        self._callbacks.append(callback)
        return callback

    def remove_callback(self, callback: GestureCallback) -> None:
        if callback in self._callbacks:
            self._callbacks.remove(callback)

    def reset(self) -> None:
        """Forget all per-hand state."""
        for det in self._detectors.values():
            det.reset()
        self._last_seen.clear()

    # -- polling core (R7) ----------------------------------------------------
    def process_landmarks(
        self, timestamp: float, observations: Sequence[HandObservation]
    ) -> FrameResult:
        """Camera-free core. Feed already-extracted hand observations."""
        hands: List[HandResult] = []
        ordinal_counts: Dict[str, int] = {}

        for obs in list(observations)[: self.max_hands]:
            side_value = obs.handedness.value
            ordinal = ordinal_counts.get(side_value, 0)
            ordinal_counts[side_value] = ordinal + 1
            key = f"{side_value}#{ordinal}"
            index = self._index_for(key)

            # Tracking gate (E8): ignore low-confidence landmarks, no firing.
            if obs.tracking_confidence < self.config.min_tracking_confidence:
                hands.append(
                    HandResult(
                        handedness=obs.handedness,
                        hand_index=index,
                        landmarks=np.asarray(obs.landmarks, dtype=np.float64),
                        flexion=float("nan"),
                        tracking_confidence=obs.tracking_confidence,
                        event=None,
                    )
                )
                continue

            detector = self._detector_for(key, obs.handedness, index)

            # Re-entry reset (E5): a real gap since this hand was last seen.
            last = self._last_seen.get(key)
            if last is not None and (timestamp - last) > self.reset_gap_seconds:
                detector.reset()

            event = detector.update(timestamp, obs.landmarks)
            self._last_seen[key] = timestamp

            hands.append(
                HandResult(
                    handedness=obs.handedness,
                    hand_index=index,
                    landmarks=np.asarray(obs.landmarks, dtype=np.float64),
                    flexion=detector.last_flexion,
                    tracking_confidence=obs.tracking_confidence,
                    event=event,
                )
            )
            if event is not None:
                self._emit(event)

        return FrameResult(timestamp=timestamp, hands=hands)

    # -- camera path (R7, needs MediaPipe) ------------------------------------
    def process_frame(
        self, frame, timestamp: Optional[float] = None
    ) -> FrameResult:
        """Extract hands from a raw BGR camera frame, then run the core.

        Requires the optional MediaPipe/OpenCV dependencies. The heavy import is
        deferred so the pure logic can be used (and tested) without them.
        """
        if timestamp is None:
            timestamp = time.monotonic()
        if self._source is None:
            from .camera import MediaPipeHandSource

            self._source = MediaPipeHandSource(max_hands=self.max_hands)
        observations = self._source.extract(frame)  # type: ignore[attr-defined]
        return self.process_landmarks(timestamp, observations)

    def close(self) -> None:
        if self._source is not None and hasattr(self._source, "close"):
            self._source.close()  # type: ignore[attr-defined]

    # -- helpers --------------------------------------------------------------
    def _index_for(self, key: str) -> int:
        if key not in self._index_registry:
            self._index_registry[key] = self._next_index
            self._next_index += 1
        return self._index_registry[key]

    def _detector_for(self, key: str, side: HandSide, index: int):
        det = self._detectors.get(key)
        if det is None:
            if self.model is not None:
                from .ml_detector import MLHandDetector

                det = MLHandDetector(side, index, self.model, self.config)
            else:
                det = HandGestureDetector(side, index, self.config)
            self._detectors[key] = det
        return det

    def _emit(self, event: GestureEvent) -> None:
        for cb in list(self._callbacks):
            cb(event)
