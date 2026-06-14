"""Detector configuration and tunable thresholds.

These defaults are deliberately *sensitive* — the brief is "you shouldn't have
to try so hard". Calibration (:mod:`gesture_tracker.calibration`) tunes them to
an individual user and persists the result to a JSON profile.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any, Dict


@dataclass(frozen=True)
class DetectorConfig:
    """Thresholds for the per-hand stroke state machine.

    Flexion is a scalar in roughly ``[0, 1]`` (0 = open hand, ~0.8 = fist),
    computed from hand landmarks. A "stroke" is a fast directional change in
    flexion. Velocity units are flexion-units per second.
    """

    # --- firing thresholds ---
    curl_delta_threshold: float = 0.16
    """Minimum signed flexion change within one directional move to fire."""

    speed_threshold: float = 0.30
    """Minimum peak |flexion velocity| (per second) within the move to fire."""

    # --- smoothing / direction ---
    smoothing_alpha: float = 0.5
    """EMA factor for flexion (1.0 = no smoothing, lower = smoother)."""

    velocity_eps: float = 0.04
    """|velocity| below this is treated as "not moving" (direction hysteresis)."""

    # --- debounce / reset (Requirement R4) ---
    cooldown_seconds: float = 0.35
    """Minimum time after a fire before the same hand can fire *the same gesture*
    again. Kept short so rapid repeated beckons/shoos (~2-3 Hz) all register; the
    retrace latch (below) is what actually prevents one stroke from re-firing."""

    opposite_cooldown_seconds: float = 1.0
    """Suppression of the *opposite* gesture right after a fire. A beckon's relax
    is the same downward-flexion motion as a shoo, so without this a beckon would
    fire a false TOWARD_CAMERA on its return stroke. Set longer than a natural
    return so repeated same-direction gestures are unaffected but return strokes
    never misfire."""

    reset_fraction: float = 0.45
    """Fraction of ``curl_delta_threshold`` the hand must retrace (reverse) after
    firing before it is allowed to fire again. Prevents one long curl or a held
    pose from re-firing."""

    # --- depth reinforcement (Requirement R3, secondary signal) ---
    use_depth_reinforcement: bool = True
    depth_bonus: float = 0.1
    """Confidence bonus added to TOWARD_CAMERA when the palm also moved toward the
    lens during the stroke. Never changes the gesture *type* — flexion is primary."""

    depth_velocity_eps: float = 0.02
    """Palm-depth velocity (toward camera) needed to grant the depth bonus."""

    # --- tracking gate (Requirement E8) ---
    min_tracking_confidence: float = 0.5
    """Landmark sets below this source confidence are ignored for that frame."""

    # --- ML detector (Requirements R3/R4) ---
    ml_confidence_threshold: float = 0.6
    """Minimum model probability for a beckon/shoo window to count as a detection."""

    ml_consecutive: int = 2
    """Number of consecutive qualifying windows required before firing (rejects
    one-off misclassifications)."""

    ml_cooldown_seconds: float = 0.6
    """After an ML fire, no new fire until this elapses AND the model has returned
    to 'nothing' (a held pose cannot re-fire)."""

    # --- history ---
    history_seconds: float = 1.5
    """How much per-hand flexion history to retain (for calibration/analysis)."""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "DetectorConfig":
        """Build a config from a dict, ignoring unknown keys (forward-compat)."""
        known = {f for f in cls.__dataclass_fields__}  # type: ignore[attr-defined]
        filtered = {k: v for k, v in data.items() if k in known}
        return cls(**filtered)

    def replace(self, **changes: Any) -> "DetectorConfig":
        """Return a new config with the given fields overridden (immutable update)."""
        data = self.to_dict()
        data.update(changes)
        return DetectorConfig.from_dict(data)


DEFAULT_CONFIG = DetectorConfig()
