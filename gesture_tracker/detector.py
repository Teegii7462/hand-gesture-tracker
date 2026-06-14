"""Per-hand gesture detection.

``StrokeDetector`` is the pure state machine: feed it ``(timestamp, flexion,
palm_depth)`` samples and it returns a gesture (type + confidence) when a
qualifying directional stroke crosses threshold. It has no knowledge of
landmarks, MediaPipe, or cameras, which is what makes the whole system testable
with synthetic data.

``HandGestureDetector`` wraps it: it computes flexion from landmarks and packages
results as :class:`GestureEvent`.

Detection model
---------------
Flexion is smoothed with an EMA. We track the *origin* (flexion at the last
direction reversal) and the *extreme* reached since. ``delta = extreme - origin``
is the signed size of the current directional move:

* ``delta > 0`` — fingers curling inward  -> ``TOWARD_ME`` (beckon)
* ``delta < 0`` — fingers extending outward -> ``TOWARD_CAMERA`` (shoo)

A gesture fires the instant ``|delta|`` and the peak speed both clear their
thresholds (low latency). After firing we enter a cooldown that only releases
once enough time has passed *and* the hand has retraced part of the way back —
so one long curl, or a held pose, never machine-guns events (R4).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Deque, List, Optional, Tuple

from .config import DetectorConfig, DEFAULT_CONFIG
from .events import GestureType, GestureEvent, HandSide
from .landmarks import compute_flexion, palm_depth


@dataclass
class _Sample:
    t: float
    flexion: float
    depth: float


class StrokeDetector:
    """Pure, camera-free directional-stroke detector for a single hand."""

    def __init__(self, config: DetectorConfig = DEFAULT_CONFIG) -> None:
        self.config = config
        self.reset()

    def reset(self) -> None:
        """Clear all state (Requirement E5: hand left and re-entered)."""
        self._smooth: Optional[float] = None
        self._prev: Optional[_Sample] = None
        # Bounded recent flexion history per hand (Requirement R2).
        self._history: Deque[Tuple[float, float]] = deque()
        self._origin: float = 0.0
        self._extreme: float = 0.0
        self._dir: int = 0
        self._peak_speed: float = 0.0
        self._depth_origin: float = 0.0
        # cooldown bookkeeping: firing is gated, but the movement tracker keeps
        # running so a stroke in progress is never lost when the timer expires.
        self._blocked_until: float = float("-inf")
        self._need_retrace: bool = False
        self._cooldown_extreme: float = 0.0
        self._cooldown_dir: int = 0
        # last fire, for asymmetric opposite-direction suppression
        self._last_fire_dir: int = 0
        self._last_fire_t: float = float("-inf")

    # -- main entry -----------------------------------------------------------
    def update(
        self, t: float, raw_flexion: float, depth: float = 0.0
    ) -> Optional[Tuple[GestureType, float]]:
        """Feed one sample. Returns ``(type, confidence)`` if a gesture fires."""
        cfg = self.config

        if self._smooth is None:  # first sample — initialize, no movement yet
            self._smooth = raw_flexion
            self._prev = _Sample(t, raw_flexion, depth)
            self._origin = raw_flexion
            self._extreme = raw_flexion
            self._depth_origin = depth
            self._record_history(t, raw_flexion)
            return None

        alpha = cfg.smoothing_alpha
        smooth = alpha * raw_flexion + (1.0 - alpha) * self._smooth
        self._record_history(t, smooth)
        assert self._prev is not None
        dt = t - self._prev.t
        if dt <= 0:  # non-monotonic timestamps: ignore the sample defensively
            return None
        velocity = (smooth - self._prev.flexion) / dt

        # instantaneous direction with hysteresis around tiny velocities
        if velocity > cfg.velocity_eps:
            inst_dir = 1
        elif velocity < -cfg.velocity_eps:
            inst_dir = -1
        else:
            inst_dir = 0

        # --- movement tracker (always runs, even during cooldown) ---
        # On a reversal the prior extreme becomes the new origin, so each fresh
        # directional move is measured from where it actually began.
        if inst_dir != 0 and inst_dir != self._dir:
            self._origin = self._extreme
            self._extreme = smooth
            self._dir = inst_dir
            self._peak_speed = abs(velocity)
            self._depth_origin = depth
        elif inst_dir != 0:
            self._peak_speed = max(self._peak_speed, abs(velocity))

        if self._dir > 0:
            self._extreme = max(self._extreme, smooth)
        elif self._dir < 0:
            self._extreme = min(self._extreme, smooth)

        delta = self._extreme - self._origin

        # --- cooldown gating (Requirement R4) ---
        # Clear the "must retrace" latch once the hand has moved back far enough
        # from where it fired. A continuous curl or held pose never retraces, so
        # it cannot re-fire; relaxing and curling again can.
        if self._need_retrace:
            reset_amount = cfg.reset_fraction * cfg.curl_delta_threshold
            if self._cooldown_dir > 0:
                retraced = smooth <= self._cooldown_extreme - reset_amount
            else:
                retraced = smooth >= self._cooldown_extreme + reset_amount
            if retraced:
                self._need_retrace = False

        event: Optional[Tuple[GestureType, float]] = None
        blocked = (t < self._blocked_until) or self._need_retrace
        if not blocked:
            event = self._maybe_fire(t, delta, depth)

        self._smooth = smooth
        self._prev = _Sample(t, smooth, depth)
        return event

    # -- firing ---------------------------------------------------------------
    def _maybe_fire(
        self, t: float, delta: float, depth: float
    ) -> Optional[Tuple[GestureType, float]]:
        cfg = self.config
        if abs(delta) < cfg.curl_delta_threshold:
            return None
        if self._peak_speed < cfg.speed_threshold:
            return None

        fire_dir = 1 if delta > 0 else -1

        # Asymmetric suppression: ignore an immediate *opposite* gesture (the
        # return stroke of the one we just fired) without penalizing repeated
        # same-direction gestures.
        if (
            self._last_fire_dir != 0
            and fire_dir == -self._last_fire_dir
            and (t - self._last_fire_t) < cfg.opposite_cooldown_seconds
        ):
            return None

        gtype = GestureType.TOWARD_ME if fire_dir > 0 else GestureType.TOWARD_CAMERA
        confidence = self._confidence(delta)

        # secondary depth cue: palm pushing toward the lens reinforces a shoo
        if (
            cfg.use_depth_reinforcement
            and gtype is GestureType.TOWARD_CAMERA
        ):
            depth_velocity = self._depth_origin - depth  # >0 == moved toward camera
            if depth_velocity > cfg.depth_velocity_eps:
                confidence = min(1.0, confidence + cfg.depth_bonus)

        # enter cooldown: block re-firing for a fixed time AND until the hand
        # retraces part of the way back (latched in self._need_retrace).
        self._blocked_until = t + cfg.cooldown_seconds
        self._need_retrace = True
        self._cooldown_extreme = self._extreme
        self._cooldown_dir = self._dir
        self._last_fire_dir = fire_dir
        self._last_fire_t = t
        return gtype, confidence

    def _confidence(self, delta: float) -> float:
        cfg = self.config
        dt = cfg.curl_delta_threshold
        st = cfg.speed_threshold
        c_delta = min(1.0, max(0.0, (abs(delta) - dt) / dt)) if dt > 0 else 1.0
        c_speed = min(1.0, max(0.0, (self._peak_speed - st) / st)) if st > 0 else 1.0
        return min(1.0, max(0.0, 0.5 + 0.25 * (c_delta + c_speed)))

    # -- history (R2) ---------------------------------------------------------
    def _record_history(self, t: float, flexion: float) -> None:
        self._history.append((t, flexion))
        cutoff = t - self.config.history_seconds
        while self._history and self._history[0][0] < cutoff:
            self._history.popleft()

    @property
    def history(self) -> List[Tuple[float, float]]:
        """Recent ``(timestamp, smoothed_flexion)`` samples within the window."""
        return list(self._history)


class HandGestureDetector:
    """Landmark-aware wrapper that emits :class:`GestureEvent` for one hand."""

    def __init__(
        self,
        handedness: HandSide,
        hand_index: int,
        config: DetectorConfig = DEFAULT_CONFIG,
    ) -> None:
        self.handedness = handedness
        self.hand_index = hand_index
        self.config = config
        self._stroke = StrokeDetector(config)
        self.last_flexion: float = 0.0

    def reset(self) -> None:
        self._stroke.reset()

    @property
    def history(self) -> List[Tuple[float, float]]:
        """Recent ``(timestamp, flexion)`` history for this hand (R2)."""
        return self._stroke.history

    def update(self, t: float, landmarks) -> Optional[GestureEvent]:
        """Compute flexion from landmarks and feed the stroke detector."""
        flexion = compute_flexion(landmarks)
        depth = palm_depth(landmarks)
        self.last_flexion = flexion
        fired = self._stroke.update(t, flexion, depth)
        if fired is None:
            return None
        gtype, confidence = fired
        return GestureEvent(
            type=gtype,
            confidence=confidence,
            handedness=self.handedness,
            hand_index=self.hand_index,
            timestamp=t,
        )
