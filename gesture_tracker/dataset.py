"""Labeled dataset recording (Requirement R10).

Saves labeled landmark sequences to a CSV in a stable, documented schema so an
ML classifier can be trained later (the model itself is out of scope for v1,
constraint C4).

CSV schema (one row per frame)
------------------------------
``sample_id, label, frame_idx, timestamp, handedness,
  x0, y0, z0, x1, y1, z1, ... x20, y20, z20``

* ``sample_id``  — integer grouping frames that belong to one gesture instance
* ``label``      — one of ``beckon`` | ``shoo`` | ``nothing``
* ``frame_idx``  — 0-based index of the frame within the sample
* ``handedness`` — ``LEFT`` | ``RIGHT``
* ``x*/y*/z*``   — the 21 MediaPipe landmark coordinates
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, List, Sequence, Tuple, Union

import numpy as np

from .events import GestureType, HandSide
from .landmarks import NUM_LANDMARKS, validate_landmarks

LABELS = ("beckon", "shoo", "nothing")

_GESTURE_TO_LABEL = {
    GestureType.TOWARD_ME: "beckon",
    GestureType.TOWARD_CAMERA: "shoo",
}

_COORD_COLUMNS = [
    f"{axis}{i}" for i in range(NUM_LANDMARKS) for axis in ("x", "y", "z")
]
HEADER = ["sample_id", "label", "frame_idx", "timestamp", "handedness"] + _COORD_COLUMNS

LandmarkSample = Tuple[float, "np.ndarray"]


def _normalize_label(label: Union[GestureType, str]) -> str:
    if isinstance(label, GestureType):
        return _GESTURE_TO_LABEL[label]
    text = str(label).lower()
    if text not in LABELS:
        raise ValueError(f"label must be one of {LABELS}, got {label!r}")
    return text


class DatasetRecorder:
    """Append labeled gesture samples to a CSV file."""

    def __init__(self, path: Union[str, Path]) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._next_sample_id = self._infer_next_id()
        self._active_id: int | None = None
        self._active_label: str | None = None
        self._active_side: HandSide | None = None
        self._frame_idx = 0
        if not self.path.exists():
            self._write_header()

    def _write_header(self) -> None:
        with self.path.open("w", newline="", encoding="utf-8") as fh:
            csv.writer(fh).writerow(HEADER)

    def _infer_next_id(self) -> int:
        if not self.path.exists():
            return 0
        max_id = -1
        with self.path.open("r", newline="", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                try:
                    max_id = max(max_id, int(row["sample_id"]))
                except (KeyError, ValueError):
                    continue
        return max_id + 1

    # -- incremental API ------------------------------------------------------
    def start_sample(
        self, label: Union[GestureType, str], handedness: HandSide
    ) -> int:
        """Begin a new sample; returns its ``sample_id``."""
        if self._active_id is not None:
            raise RuntimeError("a sample is already active; call end_sample() first")
        self._active_id = self._next_sample_id
        self._active_label = _normalize_label(label)
        self._active_side = handedness
        self._frame_idx = 0
        self._next_sample_id += 1
        return self._active_id

    def add_frame(self, landmarks: "np.ndarray", timestamp: float) -> None:
        if self._active_id is None:
            raise RuntimeError("no active sample; call start_sample() first")
        pts = validate_landmarks(landmarks)
        row = [
            self._active_id,
            self._active_label,
            self._frame_idx,
            timestamp,
            self._active_side.value,  # type: ignore[union-attr]
        ]
        row.extend(float(v) for v in pts.reshape(-1))
        with self.path.open("a", newline="", encoding="utf-8") as fh:
            csv.writer(fh).writerow(row)
        self._frame_idx += 1

    def end_sample(self) -> None:
        self._active_id = None
        self._active_label = None
        self._active_side = None
        self._frame_idx = 0

    # -- one-shot convenience -------------------------------------------------
    def record_sample(
        self,
        label: Union[GestureType, str],
        handedness: HandSide,
        frames: Sequence[LandmarkSample],
    ) -> int:
        """Record a full labeled sample in one call. Returns the ``sample_id``."""
        sid = self.start_sample(label, handedness)
        try:
            for timestamp, landmarks in frames:
                self.add_frame(landmarks, timestamp)
        finally:
            self.end_sample()
        return sid


def load_dataset(path: Union[str, Path]) -> List[Dict[str, object]]:
    """Load a recorded dataset, grouped into samples.

    Returns a list of ``{"sample_id", "label", "handedness", "timestamps",
    "landmarks"}`` dicts, where ``landmarks`` is a ``(T, 21, 3)`` array.
    """
    samples: Dict[int, Dict[str, object]] = {}
    with Path(path).open("r", newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            sid = int(row["sample_id"])
            entry = samples.setdefault(
                sid,
                {
                    "sample_id": sid,
                    "label": row["label"],
                    "handedness": row["handedness"],
                    "timestamps": [],
                    "_frames": [],
                },
            )
            coords = [float(row[c]) for c in _COORD_COLUMNS]
            entry["timestamps"].append(float(row["timestamp"]))  # type: ignore[union-attr]
            entry["_frames"].append(np.array(coords).reshape(NUM_LANDMARKS, 3))  # type: ignore[union-attr]

    result: List[Dict[str, object]] = []
    for sid in sorted(samples):
        entry = samples[sid]
        frames = entry.pop("_frames")
        entry["landmarks"] = np.stack(frames) if frames else np.empty((0, NUM_LANDMARKS, 3))
        result.append(entry)
    return result
