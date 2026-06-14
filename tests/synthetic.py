"""Synthetic hand-landmark generators for camera-free testing.

We build a geometric 21-point hand whose four non-thumb fingers curl by a
controllable amount ``curl in [0, 1]``. The flexion metric reads the bend back
out of the geometry, so feeding a time-varying ``curl`` lets us drive the
detector with realistic beckon/shoo/idle motion without a webcam.

Coordinate frame mirrors MediaPipe's normalized space: x right, y down, z depth
(more negative = closer to the lens).
"""

from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import numpy as np

from gesture_tracker.events import HandSide
from gesture_tracker.tracker import HandObservation

# Geometry constants (arbitrary units; the flexion metric is scale-invariant).
_SEG = 0.4               # length of each phalanx
_PALM_RISE = 0.5         # MCP height above the wrist
_BEND_MAX = 1.45         # radians of curl per joint at curl == 1.0
_FINGER_X = (-0.30, -0.10, 0.10, 0.30)  # index, middle, ring, pinky offsets


def _rotate_x(vec: np.ndarray, angle: float) -> np.ndarray:
    c, s = np.cos(angle), np.sin(angle)
    x, y, z = vec
    return np.array([x, c * y - s * z, s * y + c * z])


def _finger(base: np.ndarray, curl: float) -> List[np.ndarray]:
    """Return [MCP, PIP, DIP, TIP] for one finger at the given curl."""
    theta = curl * _BEND_MAX
    up = np.array([0.0, -1.0, 0.0])  # fingers point up (−y) in image space
    mcp = base
    pip = mcp + _SEG * up
    dir1 = _rotate_x(up, theta)
    dip = pip + _SEG * dir1
    dir2 = _rotate_x(up, 2.0 * theta)
    tip = dip + _SEG * dir2
    return [mcp, pip, dip, tip]


def make_hand(
    curl: float,
    wrist: Tuple[float, float, float] = (0.5, 0.7, 0.0),
    handedness: HandSide = HandSide.RIGHT,
) -> np.ndarray:
    """Build a ``(21, 3)`` landmark array for a hand at the given finger curl."""
    w = np.array(wrist, dtype=np.float64)
    pts = np.zeros((21, 3), dtype=np.float64)
    pts[0] = w

    # Build the hand in canonical (right-hand) chirality, then mirror for a left
    # hand so a left hand is a true reflection of a right one (as MediaPipe gives).
    thumb_dir = np.array([-0.6, -0.5, 0.0])
    for i in range(4):
        pts[1 + i] = w + thumb_dir * (0.25 * (i + 1))

    # Four fingers — indices 5..20.
    for fi, off_x in enumerate(_FINGER_X):
        base = w + np.array([off_x, -_PALM_RISE, 0.0])
        for j, p in enumerate(_finger(base, curl)):
            pts[5 + fi * 4 + j] = p

    if handedness is HandSide.LEFT:
        pts[:, 0] = 2.0 * w[0] - pts[:, 0]  # mirror about the wrist's x
    return pts


def make_hand_depth(
    curl: float, depth: float, handedness: HandSide = HandSide.RIGHT
) -> np.ndarray:
    """Like :func:`make_hand` but with the whole hand shifted to a given Z depth."""
    return make_hand(curl, wrist=(0.5, 0.7, depth), handedness=handedness)


# --------------------------------------------------------------------------- #
# Time-series builders
# --------------------------------------------------------------------------- #
def curl_ramp(start: float, end: float, n: int) -> List[float]:
    """A smooth-ish linear curl ramp of ``n`` samples from start to end."""
    return list(np.linspace(start, end, n))


def observations_from_curls(
    curls: Sequence[float],
    dt: float = 1.0 / 30.0,
    t0: float = 0.0,
    handedness: HandSide = HandSide.RIGHT,
    depths: Optional[Sequence[float]] = None,
    tracking_confidence: float = 1.0,
) -> List[Tuple[float, List[HandObservation]]]:
    """Turn a curl series into ``(timestamp, [HandObservation])`` frames."""
    frames: List[Tuple[float, List[HandObservation]]] = []
    for i, c in enumerate(curls):
        depth = 0.0 if depths is None else depths[i]
        hand = make_hand_depth(c, depth, handedness)
        obs = HandObservation(handedness, hand, tracking_confidence)
        frames.append((t0 + i * dt, [obs]))
    return frames


def beckon_curls(dt: float = 1.0 / 30.0) -> List[float]:
    """Open -> curl inward (flexion increases) -> relax. The inward stroke fires."""
    return curl_ramp(0.08, 0.78, 8) + curl_ramp(0.78, 0.12, 8)


def shoo_curls(dt: float = 1.0 / 30.0) -> List[float]:
    """Start curled -> extend outward (flexion decreases) -> settle. Extend fires."""
    return curl_ramp(0.75, 0.08, 8) + curl_ramp(0.08, 0.4, 6)


def gentle_beckon_curls() -> List[float]:
    """A small, low-effort beckon that should fire only after calibration."""
    return curl_ramp(0.20, 0.42, 7) + curl_ramp(0.42, 0.20, 7)


def still_curls(n: int = 30, curl: float = 0.3) -> List[float]:
    return [curl] * n
