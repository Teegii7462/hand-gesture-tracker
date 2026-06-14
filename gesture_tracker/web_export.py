"""Export a trained gesture model to a browser-runnable JSON bundle.

The website (a static Vite site) cannot load a scikit-learn ``.joblib``. Instead
it runs the *same* pipeline in TypeScript: it extracts the identical pose/window
features (a faithful port of :mod:`gesture_tracker.features`) and evaluates the
random forest from the JSON this module emits. So retraining the model and
re-exporting is all it takes for the website to pick up the improvement.

The bundle contains three things:

1. ``forest`` — every decision tree as flat arrays (``feature``, ``threshold``,
   ``left``, ``right`` and a normalized class distribution per node). Walking a
   tree and averaging the per-tree leaf distributions reproduces scikit-learn's
   ``RandomForestClassifier.predict_proba`` exactly.
2. ``config`` — the class order, gesture mapping, and the detector thresholds the
   TypeScript ``MLHandDetector`` debounce needs, plus the feature-layout
   constants so the port can assert it agrees with Python.
3. ``golden`` — a handful of real landmark windows with the features and class
   probabilities Python computed for them. A website test feeds the same raw
   landmarks through the TS pipeline and asserts it matches, so the port can
   never silently drift from this module.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Union

import numpy as np

from .config import DEFAULT_CONFIG, DetectorConfig
from .features import (
    FEATURE_DIM,
    POSE_DIM,
    WINDOW_SIZE,
    frame_record,
    window_features,
)
from .model import LABEL_TO_GESTURE, GestureModel

# Default landing spot: the sibling portfolio site's public assets. Resolved
# relative to the tracker repo root so a plain `export_web.py` "just works" when
# the two projects sit next to each other.
_REPO_ROOT = Path(__file__).resolve().parent.parent
_WEBSITE_ROOT = _REPO_ROOT.parent / "Nandia Egch"
# The runtime model ships from /public (served, fetched by the site).
DEFAULT_WEB_DIR = _WEBSITE_ROOT / "public" / "hand-model"
# The golden fixtures are a TEST artifact — they live with the test, never served.
DEFAULT_GOLDEN_DIR = _WEBSITE_ROOT / "src" / "lib" / "gesture" / "__fixtures__"
MODEL_FILENAME = "gesture-model.json"
GOLDEN_FILENAME = "gesture-golden.json"

# Schema version: bump if the JSON shape changes so the website can refuse a
# bundle it doesn't understand instead of misbehaving.
SCHEMA_VERSION = 1

_FLOAT_ROUND = 7  # significant-ish digits kept in the JSON (keeps the file small)


def _round(x: float) -> float:
    return float(np.round(float(x), _FLOAT_ROUND))


def _tree_to_dict(tree) -> Dict[str, object]:
    """Flatten one ``sklearn`` decision tree into JSON-friendly arrays.

    ``value`` is the normalized class distribution at each node; only leaf nodes
    are ever read at inference time, but storing it per node keeps the format
    trivial. Normalizing here matches how a forest averages its trees'
    probabilities (``class_weight`` is already baked into ``tree_.value``).
    """
    t = tree.tree_
    values = t.value.reshape(t.node_count, -1).astype(np.float64)
    totals = values.sum(axis=1, keepdims=True)
    totals[totals == 0.0] = 1.0
    probs = values / totals
    return {
        "feature": [int(f) for f in t.feature],
        "threshold": [_round(v) for v in t.threshold],
        "left": [int(c) for c in t.children_left],
        "right": [int(c) for c in t.children_right],
        "value": [[_round(p) for p in row] for row in probs],
    }


def _build_forest(model: GestureModel) -> Dict[str, object]:
    estimator = model._estimator  # noqa: SLF001 (intentional: we own this class)
    if estimator is None:
        raise ValueError("model is not trained; nothing to export")
    classes = [str(c) for c in estimator.classes_]
    return {
        "classes": classes,
        "n_estimators": len(estimator.estimators_),
        "trees": [_tree_to_dict(tree) for tree in estimator.estimators_],
    }


def _build_config(classes: Sequence[str], config: DetectorConfig) -> Dict[str, object]:
    return {
        "classes": list(classes),
        # label -> "TOWARD_ME" / "TOWARD_CAMERA"; classes not here are inert.
        "gestureForLabel": dict(LABEL_TO_GESTURE),
        "windowSize": WINDOW_SIZE,
        "poseDim": POSE_DIM,
        "featureDim": FEATURE_DIM,
        "detector": {
            "confidenceThreshold": config.ml_confidence_threshold,
            "consecutive": config.ml_consecutive,
            "cooldownSeconds": config.ml_cooldown_seconds,
            "resetGapSeconds": 0.4,  # GestureTracker.reset_gap_seconds default
            "minTrackingConfidence": config.min_tracking_confidence,
        },
    }


def _golden_examples(
    model: GestureModel,
    dataset_path: Union[str, Path],
    *,
    limit: int = 12,
) -> List[Dict[str, object]]:
    """Sample real landmark windows and record Python's features + predictions.

    One window per sample (the first ``WINDOW_SIZE`` frames) across a spread of
    samples is plenty to pin down the feature math. Returns ``[]`` if the dataset
    is missing — the bundle is still valid, the website just skips the
    cross-language parity assertion.
    """
    path = Path(dataset_path)
    if not path.exists():
        return []
    from .dataset import load_dataset
    from .events import HandSide

    samples = load_dataset(path)
    usable = [s for s in samples if np.asarray(s["landmarks"]).shape[0] >= WINDOW_SIZE]
    if not usable:
        return []
    # Spread the picks across the dataset rather than taking the first N in a row.
    step = max(1, len(usable) // limit)
    picks = usable[::step][:limit]

    examples: List[Dict[str, object]] = []
    for sample in picks:
        landmarks = np.asarray(sample["landmarks"], dtype=np.float64)
        side = HandSide(sample["handedness"])
        window = landmarks[:WINDOW_SIZE]
        poses, wrists = [], []
        for frame in window:
            pose, wrist = frame_record(frame, side)
            poses.append(pose)
            wrists.append(wrist)
        feats = window_features(np.array(poses), np.array(wrists))
        proba = model.predict_proba(feats)
        label, prob = model.predict(feats)
        examples.append(
            {
                "handedness": side.value,
                # Full precision so the website's parity test can recompute the
                # exact same features (rounding here would mask real drift).
                "landmarks": [[[float(v) for v in pt] for pt in frame] for frame in window],
                "expectedFeatures": [float(v) for v in feats],
                "expectedProba": {k: _round(v) for k, v in proba.items()},
                "expectedLabel": label,
                "expectedConfidence": _round(prob),
            }
        )
    return examples


def export_web_model(
    model_path: Union[str, Path] = "hand_model.joblib",
    dataset_path: Union[str, Path] = "gestures_dataset.csv",
    out_dir: Union[str, Path, None] = None,
    golden_dir: Union[str, Path, None] = None,
    *,
    config: DetectorConfig = DEFAULT_CONFIG,
) -> Path:
    """Write ``gesture-model.json`` (and the golden test fixtures) for the website.

    ``out_dir`` is the served model dir (default: the site's ``public/hand-model``).
    ``golden_dir`` is where the test fixtures go (default: the site's
    ``src/lib/gesture/__fixtures__``) — kept out of ``public`` so they never ship.

    Returns the path of the model JSON. Raises ``FileNotFoundError`` if the model
    file is missing or ``ValueError`` if it isn't trained.
    """
    model_path = Path(model_path)
    if not model_path.exists():
        raise FileNotFoundError(f"no model at {model_path}; train one first")
    model = GestureModel.load(model_path)

    forest = _build_forest(model)
    cfg = _build_config(forest["classes"], config)  # type: ignore[arg-type]
    golden = _golden_examples(model, dataset_path)

    out_dir = Path(out_dir) if out_dir is not None else DEFAULT_WEB_DIR
    golden_dir = Path(golden_dir) if golden_dir is not None else DEFAULT_GOLDEN_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    golden_dir.mkdir(parents=True, exist_ok=True)

    model_json = {"schema": SCHEMA_VERSION, "config": cfg, "forest": forest}
    golden_json = {"schema": SCHEMA_VERSION, "examples": golden}

    model_out = out_dir / MODEL_FILENAME
    model_out.write_text(json.dumps(model_json, separators=(",", ":")))
    (golden_dir / GOLDEN_FILENAME).write_text(json.dumps(golden_json, separators=(",", ":")))

    size_kb = model_out.stat().st_size / 1024
    print(
        f"[web-export] wrote {model_out} ({size_kb:.0f} KB, "
        f"{forest['n_estimators']} trees) + {len(golden)} golden examples"
    )
    return model_out


def try_export_web_model(
    model_path: Union[str, Path],
    dataset_path: Union[str, Path],
    out_dir: Union[str, Path, None] = None,
    golden_dir: Union[str, Path, None] = None,
) -> Optional[Path]:
    """Best-effort export used by the train hooks: never raises.

    Training should still succeed even if the website folder isn't present (the
    two repos may not be checked out side by side), so failures here only warn.
    """
    try:
        return export_web_model(model_path, dataset_path, out_dir, golden_dir)
    except Exception as exc:  # noqa: BLE001 (export must never break training)
        print(f"[web-export] skipped: {exc}")
        return None
