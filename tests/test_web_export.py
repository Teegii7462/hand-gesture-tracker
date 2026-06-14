"""The browser export bundle must faithfully reproduce the trained model.

The website re-implements inference in TypeScript from this JSON, so the bundle's
flattened forest has to give the same probabilities scikit-learn does. These tests
walk the exported trees in pure Python (mirroring the website's `forest.ts`) and
assert agreement, plus check the bundle/golden shapes. The matching TypeScript
parity test lives in the website repo (`src/lib/gesture/gesture.test.ts`).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from gesture_tracker.dataset import DatasetRecorder
from gesture_tracker.events import HandSide
from gesture_tracker.features import FEATURE_DIM
from gesture_tracker.model import GestureModel
from gesture_tracker.training import build_windows
from gesture_tracker.web_export import SCHEMA_VERSION, export_web_model

from .ml_synthetic import gesture_clip, training_samples


@pytest.fixture(scope="module")
def exported(tmp_path_factory):
    """Train a small model, record a dataset, and export the web bundle."""
    rng = np.random.default_rng(0)
    samples = training_samples(rng)
    X, y = build_windows(samples)
    model = GestureModel.train(X, y)

    out = tmp_path_factory.mktemp("web")
    model_path = out / "hand_model.joblib"
    model.save(model_path)

    dataset_path = out / "gestures_dataset.csv"
    recorder = DatasetRecorder(dataset_path)
    for kind in ("beckon", "shoo", "nothing"):
        for _ in range(3):
            clip = gesture_clip(kind, HandSide.RIGHT, rng)
            frames = [(i / 30.0, clip[i]) for i in range(len(clip))]
            recorder.record_sample(kind, HandSide.RIGHT, frames)

    model_out = export_web_model(model_path, dataset_path, out / "public", out / "golden")
    bundle = json.loads(Path(model_out).read_text())
    golden = json.loads((out / "golden" / "gesture-golden.json").read_text())
    return model, bundle, golden


def _forest_proba(forest: dict, x) -> np.ndarray:
    """Mirror of the website `forest.ts`: average per-tree leaf distributions."""
    n_classes = len(forest["classes"])
    acc = np.zeros(n_classes)
    for tree in forest["trees"]:
        node = 0
        while tree["left"][node] != -1:  # leaves have left == -1
            node = (
                tree["left"][node]
                if x[tree["feature"][node]] <= tree["threshold"][node]
                else tree["right"][node]
            )
        acc += np.asarray(tree["value"][node])
    return acc / len(forest["trees"])


def test_bundle_shape(exported):
    _model, bundle, _golden = exported
    assert bundle["schema"] == SCHEMA_VERSION
    cfg = bundle["config"]
    assert cfg["featureDim"] == FEATURE_DIM
    assert cfg["classes"] == bundle["forest"]["classes"]
    assert cfg["gestureForLabel"] == {"beckon": "TOWARD_ME", "shoo": "TOWARD_CAMERA"}
    assert len(bundle["forest"]["trees"]) == bundle["forest"]["n_estimators"]


def test_golden_examples_present_and_consistent(exported):
    _model, bundle, golden = exported
    assert golden["schema"] == SCHEMA_VERSION
    assert len(golden["examples"]) > 0
    for ex in golden["examples"]:
        assert len(ex["expectedFeatures"]) == FEATURE_DIM
        assert len(ex["landmarks"]) > 0
        assert len(ex["landmarks"][0]) == 21
        assert len(ex["landmarks"][0][0]) == 3


def test_flattened_forest_matches_sklearn(exported):
    model, bundle, golden = exported
    classes = bundle["forest"]["classes"]
    for ex in golden["examples"]:
        x = np.asarray(ex["expectedFeatures"], dtype=np.float64)
        sk = model.predict_proba(x)  # {label: prob}
        ours = _forest_proba(bundle["forest"], x)
        for i, label in enumerate(classes):
            assert ours[i] == pytest.approx(sk[label], abs=1e-9)
        # argmax label agrees with what the bundle recorded
        assert classes[int(np.argmax(ours))] == ex["expectedLabel"]
