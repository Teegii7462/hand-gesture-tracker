"""Public data types emitted by the tracker.

All event/result types are immutable (frozen dataclasses) so consumers can hold
on to them without worrying about the tracker mutating them later (see the
project immutability rule).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import List, Optional

import numpy as np


class GestureType(str, Enum):
    """The two gestures this library recognizes."""

    TOWARD_ME = "TOWARD_ME"  # beckon: fingers curl inward, "come here"
    TOWARD_CAMERA = "TOWARD_CAMERA"  # shoo: fingers/palm push outward, "go away"


class HandSide(str, Enum):
    """Which hand produced an observation, as reported by the landmark source."""

    LEFT = "LEFT"
    RIGHT = "RIGHT"


@dataclass(frozen=True)
class GestureEvent:
    """A single fired gesture (Requirement R6).

    Attributes
    ----------
    type:
        ``TOWARD_ME`` (beckon) or ``TOWARD_CAMERA`` (shoo).
    confidence:
        Strength of the stroke, in ``[0.0, 1.0]``. ~0.5 means a just-past-threshold
        gesture; ~1.0 means a strong, unambiguous stroke.
    handedness:
        ``LEFT`` / ``RIGHT`` for the hand that fired.
    hand_index:
        Stable integer id for the hand within this tracker session.
    timestamp:
        Seconds (monotonic-ish, supplied by the caller) at which the stroke
        crossed threshold.
    """

    type: GestureType
    confidence: float
    handedness: HandSide
    hand_index: int
    timestamp: float

    def __post_init__(self) -> None:
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError(f"confidence must be in [0,1], got {self.confidence}")


@dataclass(frozen=True)
class HandResult:
    """Per-hand state for one processed frame."""

    handedness: HandSide
    hand_index: int
    landmarks: np.ndarray  # shape (21, 3)
    flexion: float
    tracking_confidence: float
    event: Optional[GestureEvent] = None


@dataclass(frozen=True)
class FrameResult:
    """Result of processing a single frame (Requirement R7)."""

    timestamp: float
    hands: List[HandResult] = field(default_factory=list)

    @property
    def events(self) -> List[GestureEvent]:
        """All gesture events fired on this frame (possibly from both hands)."""
        return [h.event for h in self.hands if h.event is not None]
