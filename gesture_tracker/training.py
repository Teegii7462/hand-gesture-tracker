"""Turn a recorded dataset into windowed training examples and fit a model.

A recorded sample is a sequence of frames with one label. We slide a fixed-size
window across it; each window becomes one training row. Near-static windows taken
from a beckon/shoo recording (the idle moments before/after the actual motion) are
relabeled ``nothing`` so the model is not taught that a still hand is a gesture.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Sequence, Tuple, Union

import numpy as np

from .dataset import load_dataset
from .events import HandSide
from .features import WINDOW_SIZE, frame_record, window_features
from .model import GestureModel

# A window from a gesture clip with activity below this is treated as idle.
IDLE_ACTIVITY_FLOOR = 0.06


def _activity(poses: np.ndarray, wrists: np.ndarray) -> float:
    """Combined pose-shape variability AND wrist motion.

    Including wrist motion matters: a shoo is largely a forward palm *push* (wrist
    depth motion) with little finger-curl change, so a pose-only metric would
    wrongly flag it as idle.
    """
    pose_var = float(np.sum(poses.std(axis=0)))
    wrist_path = float(np.linalg.norm(np.diff(wrists, axis=0), axis=1).sum())
    return pose_var + wrist_path


def build_windows(
    samples: Sequence[dict],
    window_size: int = WINDOW_SIZE,
    stride: int = 4,
    relabel_idle: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """Build ``(X, y)`` from :func:`gesture_tracker.dataset.load_dataset` output."""
    rows: List[np.ndarray] = []
    labels: List[str] = []
    for sample in samples:
        landmarks = np.asarray(sample["landmarks"], dtype=np.float64)
        if landmarks.shape[0] < window_size:
            continue
        side = HandSide(sample["handedness"])
        label = str(sample["label"])

        pose_list, wrist_list = [], []
        for frame in landmarks:
            pose, wrist = frame_record(frame, side)
            pose_list.append(pose)
            wrist_list.append(wrist)
        pose_arr = np.array(pose_list)
        wrist_arr = np.array(wrist_list)

        for start in range(0, landmarks.shape[0] - window_size + 1, stride):
            wp = pose_arr[start:start + window_size]
            ww = wrist_arr[start:start + window_size]
            row_label = label
            if relabel_idle and label != "nothing" and _activity(wp, ww) < IDLE_ACTIVITY_FLOOR:
                row_label = "nothing"
            rows.append(window_features(wp, ww))
            labels.append(row_label)

    if not rows:
        return np.empty((0,)), np.empty((0,), dtype=object)
    return np.vstack(rows), np.array(labels)


def train_from_dataset(
    dataset_path: Union[str, Path],
    window_size: int = WINDOW_SIZE,
    stride: int = 4,
    test_size: float = 0.25,
    random_state: int = 0,
) -> Tuple[GestureModel, Dict[str, object]]:
    """Load a dataset, build windows, train, and return ``(model, report)``."""
    samples = load_dataset(dataset_path)
    X, y = build_windows(samples, window_size, stride)
    if len(X) == 0:
        raise ValueError("no training windows; record more / longer samples")

    report: Dict[str, object] = {
        "n_windows": int(len(X)),
        "class_counts": {c: int((y == c).sum()) for c in sorted(set(y.tolist()))},
    }

    # Held-out evaluation when we have enough of each class; otherwise train on all.
    unique, counts = np.unique(y, return_counts=True)
    can_split = len(unique) >= 2 and counts.min() >= 2 and len(X) >= 8
    if can_split:
        from sklearn.model_selection import train_test_split

        X_tr, X_te, y_tr, y_te = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )
        model = GestureModel.train(X_tr, y_tr, random_state=random_state)
        report["heldout_accuracy"] = float((_predict_labels(model, X_te) == y_te).mean())
        report["test_n"] = int(len(X_te))
    else:
        model = GestureModel.train(X, y, random_state=random_state)
        report["heldout_accuracy"] = None

    # Retrain on all data for the final saved model.
    final = GestureModel.train(X, y, random_state=random_state)
    return final, report


def _predict_labels(model: GestureModel, X: np.ndarray) -> np.ndarray:
    return np.array([model.predict(row)[0] for row in X])
