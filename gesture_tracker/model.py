"""Trained gesture classifier (scikit-learn random forest).

Maps a window feature vector (:func:`gesture_tracker.features.window_features`) to
one of three classes: ``nothing`` / ``beckon`` / ``shoo``. A random forest is used
because it trains in seconds on a few minutes of one person's data, needs no
feature scaling, handles the class imbalance (lots of ``nothing``), and exposes
calibrated-enough class probabilities for a confidence threshold.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Sequence, Tuple, Union

import numpy as np

LABELS = ("nothing", "beckon", "shoo")
LABEL_TO_GESTURE = {"beckon": "TOWARD_ME", "shoo": "TOWARD_CAMERA"}


class GestureModel:
    """Thin wrapper around a scikit-learn classifier with label bookkeeping."""

    def __init__(self, estimator=None, labels: Sequence[str] = LABELS) -> None:
        self._estimator = estimator
        self.labels: List[str] = list(labels)

    @property
    def is_trained(self) -> bool:
        return self._estimator is not None

    # -- training -------------------------------------------------------------
    @classmethod
    def train(
        cls,
        features: np.ndarray,
        labels: Sequence[str],
        n_estimators: int = 250,
        random_state: int = 0,
    ) -> "GestureModel":
        from sklearn.ensemble import RandomForestClassifier

        X = np.asarray(features, dtype=np.float64)
        y = np.asarray(labels)
        if X.ndim != 2 or len(X) != len(y):
            raise ValueError("features must be (n_samples, n_features) aligned with labels")

        estimator = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=None,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=random_state,
            n_jobs=-1,
        )
        estimator.fit(X, y)
        return cls(estimator, labels=list(estimator.classes_))

    # -- inference ------------------------------------------------------------
    def predict(self, feature_vector: np.ndarray) -> Tuple[str, float]:
        """Return ``(label, probability)`` for a single window feature vector."""
        probs = self.predict_proba(feature_vector)
        label = max(probs, key=probs.get)
        return label, probs[label]

    def predict_proba(self, feature_vector: np.ndarray) -> Dict[str, float]:
        if not self.is_trained:
            raise RuntimeError("model is not trained")
        x = np.asarray(feature_vector, dtype=np.float64).reshape(1, -1)
        row = self._estimator.predict_proba(x)[0]
        return {label: float(p) for label, p in zip(self._estimator.classes_, row)}

    # -- persistence ----------------------------------------------------------
    def save(self, path: Union[str, Path]) -> None:
        import joblib

        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"estimator": self._estimator, "labels": self.labels}, p)

    @classmethod
    def load(cls, path: Union[str, Path]) -> "GestureModel":
        import joblib

        data = joblib.load(Path(path))
        return cls(data["estimator"], labels=data.get("labels", LABELS))
