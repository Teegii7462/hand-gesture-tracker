"""Hand-landmark geometry: turn 21 (x, y, z) points into a flexion scalar.

The flexion metric is the average bend angle of the four non-thumb fingers,
normalized to roughly ``[0, 1]``. It is translation-, scale-, and rotation-
invariant (it is built from angles between bone vectors), so it is robust to the
hand moving around the frame or being closer/further from the camera.
"""

from __future__ import annotations

import numpy as np

NUM_LANDMARKS = 21

# MediaPipe Hands landmark indices.
WRIST = 0
# (MCP, PIP, DIP, TIP) per finger.
_FINGERS = {
    "index": (5, 6, 7, 8),
    "middle": (9, 10, 11, 12),
    "ring": (13, 14, 15, 16),
    "pinky": (17, 18, 19, 20),
}
# Palm landmarks used for the depth (Z) signal.
_PALM = (WRIST, 5, 9, 13, 17)

_EPS = 1e-8


def validate_landmarks(landmarks: np.ndarray) -> np.ndarray:
    """Coerce to a float ``(21, 3)`` array, raising on the wrong shape."""
    arr = np.asarray(landmarks, dtype=np.float64)
    if arr.shape != (NUM_LANDMARKS, 3):
        raise ValueError(
            f"landmarks must have shape ({NUM_LANDMARKS}, 3), got {arr.shape}"
        )
    return arr


def _bend_angle(mcp: np.ndarray, pip: np.ndarray, tip: np.ndarray) -> float:
    """Angle (radians, 0..pi) between the proximal and distal finger segments.

    0 -> perfectly straight finger, pi -> fully folded back.
    """
    proximal = pip - mcp
    distal = tip - pip
    n1 = np.linalg.norm(proximal)
    n2 = np.linalg.norm(distal)
    if n1 < _EPS or n2 < _EPS:
        return 0.0
    cos = float(np.dot(proximal, distal) / (n1 * n2))
    cos = max(-1.0, min(1.0, cos))
    return float(np.arccos(cos))


def compute_flexion(landmarks: np.ndarray) -> float:
    """Average normalized finger curl of the four non-thumb fingers.

    Returns a value in ``[0, 1]``: ~0 for a flat open hand, ~0.7-0.9 for a fist.
    The thumb is excluded because its bend is dominated by abduction, which is
    noisy for the beckon/shoo distinction.
    """
    pts = validate_landmarks(landmarks)
    angles = []
    for mcp_i, pip_i, _dip_i, tip_i in _FINGERS.values():
        angle = _bend_angle(pts[mcp_i], pts[pip_i], pts[tip_i])
        angles.append(angle / np.pi)
    return float(np.mean(angles))


def palm_depth(landmarks: np.ndarray) -> float:
    """Mean Z of the palm landmarks.

    In MediaPipe's coordinate frame smaller (more negative) Z is closer to the
    camera, so a *decreasing* palm depth over time means the palm is pushing
    toward the lens — the secondary cue for a shoo.
    """
    pts = validate_landmarks(landmarks)
    return float(np.mean(pts[list(_PALM), 2]))
