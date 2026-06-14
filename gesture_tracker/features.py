"""Feature extraction for the learned gesture classifier.

Two stages:

1. :func:`frame_record` turns one hand's 21 landmarks into a compact, pose-only
   feature vector that is **translation-, scale-, and handedness-invariant** (a
   left and a right hand making the same shape produce the same features), plus
   the raw wrist position used only for window-level motion.

2. :func:`window_features` aggregates a rolling window of frame records into the
   final vector fed to the model. It captures both the *shape* and the *motion*
   over ~0.5s — crucially including per-feature standard deviation, so a perfectly
   still hand (all std ≈ 0) is easy for the model to label ``nothing``.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np

from .events import HandSide
from .landmarks import validate_landmarks

WINDOW_SIZE = 16  # frames per classification window (~0.5s at 30 fps)

WRIST = 0
_FINGERS = ((5, 6, 7, 8), (9, 10, 11, 12), (13, 14, 15, 16), (17, 18, 19, 20))
_FINGERTIPS = (8, 12, 16, 20)
_INDEX_MCP, _PINKY_MCP, _MIDDLE_MCP = 5, 17, 9
_EPS = 1e-8

# Length of the per-frame pose vector (see _pose_vector).
POSE_DIM = 4 + 1 + 3 + len(_FINGERTIPS) * 3  # curls + mean + palm normal + tips = 20


def _canonical(landmarks: np.ndarray, handedness: HandSide):
    """Wrist-center, scale-normalize, and mirror left hands to one chirality."""
    pts = validate_landmarks(landmarks).copy()
    wrist = pts[WRIST].copy()
    centered = pts - wrist
    scale = float(np.linalg.norm(centered[_MIDDLE_MCP]))  # wrist->middle-MCP length
    if scale < _EPS:
        scale = 1.0
    centered /= scale
    if handedness is HandSide.LEFT:  # mirror so both hands share one chirality
        centered[:, 0] = -centered[:, 0]
    return centered, scale, wrist


def _bend(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    v1, v2 = b - a, c - b
    n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
    if n1 < _EPS or n2 < _EPS:
        return 0.0
    cos = float(np.dot(v1, v2) / (n1 * n2))
    return float(np.arccos(max(-1.0, min(1.0, cos))) / np.pi)


def _pose_vector(pts: np.ndarray) -> np.ndarray:
    curls = [_bend(pts[mcp], pts[pip], pts[tip]) for mcp, pip, _dip, tip in _FINGERS]
    mean_curl = float(np.mean(curls))

    v1 = pts[_INDEX_MCP] - pts[WRIST]
    v2 = pts[_PINKY_MCP] - pts[WRIST]
    normal = np.cross(v1, v2)
    nn = np.linalg.norm(normal)
    normal = normal / nn if nn > _EPS else np.zeros(3)

    tips = pts[list(_FINGERTIPS)].reshape(-1)  # 12 values, wrist-relative + scaled
    return np.concatenate([curls, [mean_curl], normal, tips]).astype(np.float64)


def frame_record(
    landmarks: np.ndarray, handedness: HandSide
) -> Tuple[np.ndarray, np.ndarray]:
    """Return ``(pose_vector[POSE_DIM], raw_wrist_xyz[3])`` for one frame."""
    pts, _scale, wrist = _canonical(landmarks, handedness)
    return _pose_vector(pts), wrist.astype(np.float64)


def window_features(poses: np.ndarray, wrists: np.ndarray) -> np.ndarray:
    """Aggregate a window of frame records into the model's input vector.

    ``poses`` is ``(W, POSE_DIM)``, ``wrists`` is ``(W, 3)``. Output length is
    ``4 * POSE_DIM + 6``.
    """
    poses = np.asarray(poses, dtype=np.float64)
    wrists = np.asarray(wrists, dtype=np.float64)

    mean = poses.mean(axis=0)
    std = poses.std(axis=0)
    net = poses[-1] - poses[0]
    step = np.abs(np.diff(poses, axis=0)) if len(poses) > 1 else np.zeros((1, poses.shape[1]))
    peak_vel = step.max(axis=0)

    # wrist motion (the toward/away and lateral signal)
    disp = wrists[-1] - wrists[0]  # dx, dy, dz
    wsteps = np.linalg.norm(np.diff(wrists, axis=0), axis=1) if len(wrists) > 1 else np.zeros(1)
    path_len = float(wsteps.sum())
    peak_speed = float(wsteps.max()) if wsteps.size else 0.0

    return np.concatenate(
        [mean, std, net, peak_vel, disp, [path_len, peak_speed]]
    ).astype(np.float64)


FEATURE_DIM = 4 * POSE_DIM + 5  # mean+std+net+peak_vel (4*POSE_DIM) + disp(3) + 2
