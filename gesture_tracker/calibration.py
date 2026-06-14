"""Per-user calibration (Requirement R9).

The user performs a handful of beckons and shoos. For each rep we measure how
big the flexion swing was and how fast it moved, then lower the firing
thresholds so the user's *weakest deliberate* gesture still clears them — that
is what makes it feel effortless. Thresholds are capped at the (already
sensitive) defaults, so calibration can only ever *increase* sensitivity, never
reduce it below the shipped baseline.

The tuned :class:`DetectorConfig` is persisted to a small JSON profile and can be
reloaded on the next run.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Sequence, Tuple, Union

import numpy as np

from .config import DetectorConfig, DEFAULT_CONFIG
from .events import GestureType
from .landmarks import compute_flexion

# A rep is a time series of (timestamp, flexion) OR (timestamp, landmarks).
FlexionSample = Tuple[float, float]
LandmarkSample = Tuple[float, "np.ndarray"]

PROFILE_VERSION = 1

# Hard floors so calibration never tunes into landmark noise.
_DELTA_FLOOR = 0.06
_SPEED_FLOOR = 0.12
# Fraction of the weakest observed rep that the threshold is set to.
_SENSITIVITY_MARGIN = 0.6


def _rep_metrics(samples: Sequence[FlexionSample], alpha: float) -> Tuple[float, float]:
    """Return ``(delta, peak_speed)`` for one rep's flexion series."""
    if len(samples) < 2:
        return 0.0, 0.0
    smooth = samples[0][1]
    smoothed: List[Tuple[float, float]] = [(samples[0][0], smooth)]
    for t, f in samples[1:]:
        smooth = alpha * f + (1.0 - alpha) * smooth
        smoothed.append((t, smooth))
    values = [s for _, s in smoothed]
    delta = max(values) - min(values)
    peak_speed = 0.0
    for (t0, s0), (t1, s1) in zip(smoothed, smoothed[1:]):
        dt = t1 - t0
        if dt > 0:
            peak_speed = max(peak_speed, abs(s1 - s0) / dt)
    return delta, peak_speed


@dataclass
class Calibrator:
    """Collects labeled reps and tunes a :class:`DetectorConfig`."""

    base_config: DetectorConfig = DEFAULT_CONFIG
    _deltas: List[float] = field(default_factory=list)
    _speeds: List[float] = field(default_factory=list)
    _counts: Dict[str, int] = field(default_factory=lambda: {"TOWARD_ME": 0, "TOWARD_CAMERA": 0})

    # -- recording ------------------------------------------------------------
    def add_rep(
        self, label: Union[GestureType, str], samples: Sequence[FlexionSample]
    ) -> None:
        """Add one labeled rep given a ``(timestamp, flexion)`` series."""
        delta, speed = _rep_metrics(samples, self.base_config.smoothing_alpha)
        if delta <= 0.0:
            return  # ignore empty / static reps
        self._deltas.append(delta)
        self._speeds.append(speed)
        key = label.value if isinstance(label, GestureType) else str(label)
        self._counts[key] = self._counts.get(key, 0) + 1

    def add_rep_from_landmarks(
        self, label: Union[GestureType, str], samples: Sequence[LandmarkSample]
    ) -> None:
        """Add one labeled rep given a ``(timestamp, landmarks)`` series."""
        flex_samples = [(t, compute_flexion(lm)) for t, lm in samples]
        self.add_rep(label, flex_samples)

    @property
    def rep_count(self) -> int:
        return len(self._deltas)

    # -- tuning (R9) ----------------------------------------------------------
    def tune(self) -> DetectorConfig:
        """Return a config tuned to the recorded reps.

        Raises ``ValueError`` if no usable reps were recorded.
        """
        if not self._deltas:
            raise ValueError("no reps recorded; cannot calibrate")

        weakest_delta = min(self._deltas)
        weakest_speed = min(self._speeds)

        delta_thresh = max(_DELTA_FLOOR, _SENSITIVITY_MARGIN * weakest_delta)
        speed_thresh = max(_SPEED_FLOOR, _SENSITIVITY_MARGIN * weakest_speed)

        # Never reduce sensitivity below the shipped defaults.
        delta_thresh = min(delta_thresh, self.base_config.curl_delta_threshold)
        speed_thresh = min(speed_thresh, self.base_config.speed_threshold)

        return self.base_config.replace(
            curl_delta_threshold=delta_thresh,
            speed_threshold=speed_thresh,
        )

    def meta(self) -> Dict[str, object]:
        return {
            "rep_count": self.rep_count,
            "counts": dict(self._counts),
            "deltas": [round(d, 5) for d in self._deltas],
            "speeds": [round(s, 5) for s in self._speeds],
        }

    # -- persistence ----------------------------------------------------------
    def save(self, path: Union[str, Path]) -> DetectorConfig:
        """Tune and write a JSON profile. Returns the tuned config."""
        config = self.tune()
        save_profile(path, config, self.meta())
        return config


def save_profile(
    path: Union[str, Path], config: DetectorConfig, meta: Dict[str, object] | None = None
) -> None:
    """Write a config (+ optional metadata) to a JSON profile file."""
    payload = {
        "version": PROFILE_VERSION,
        "config": config.to_dict(),
        "meta": meta or {},
    }
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def load_profile(path: Union[str, Path]) -> Tuple[DetectorConfig, Dict[str, object]]:
    """Load ``(config, meta)`` from a JSON profile written by :func:`save_profile`."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    config = DetectorConfig.from_dict(data.get("config", {}))
    meta = data.get("meta", {})
    return config, meta


def load_config(path: Union[str, Path]) -> DetectorConfig:
    """Convenience: load just the :class:`DetectorConfig` from a profile."""
    return load_profile(path)[0]
