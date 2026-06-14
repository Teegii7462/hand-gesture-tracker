"""Trained-model pipeline: training, accuracy, real-time detection (R3, R4, R10).

These tests stand in for the user's own record→train→use loop using synthetic
beckon/shoo/nothing clips, and lock in the behavior that motivated the ML switch:
static hands must not fire, and both hands must work one at a time.
"""

import numpy as np
import pytest

from gesture_tracker import (
    DetectorConfig,
    GestureModel,
    GestureTracker,
    GestureType,
    MLHandDetector,
    build_windows,
)
from gesture_tracker.events import HandSide
from gesture_tracker.tracker import HandObservation
from .ml_synthetic import gesture_clip, training_samples
from .synthetic import make_hand


@pytest.fixture(scope="module")
def trained():
    rng = np.random.default_rng(0)
    samples = training_samples(rng)
    X, y = build_windows(samples)
    model = GestureModel.train(X, y)
    return model


def _run(model, clip, side=HandSide.RIGHT):
    tracker = GestureTracker(DetectorConfig(), max_hands=1, model=model)
    seen = []
    tracker.on_gesture(lambda e: seen.append(e))
    for i, hand in enumerate(clip):
        tracker.process_landmarks(i / 30.0, [HandObservation(side, hand)])
    return seen


# -- model lifecycle ---------------------------------------------------------
def test_model_train_predict_save_load(tmp_path, trained):
    feats = build_windows(training_samples(np.random.default_rng(5)))[0][:1]
    label, prob = trained.predict(feats[0])
    assert label in ("nothing", "beckon", "shoo")
    assert 0.0 <= prob <= 1.0

    path = tmp_path / "m.joblib"
    trained.save(path)
    reloaded = GestureModel.load(path)
    assert reloaded.predict(feats[0]) == (label, pytest.approx(prob))


def test_predict_before_training_raises():
    with pytest.raises(RuntimeError):
        GestureModel().predict(np.zeros(10))


# -- dataset / training ------------------------------------------------------
def test_build_windows_covers_all_classes():
    X, y = build_windows(training_samples(np.random.default_rng(1)))
    assert X.shape[0] == y.shape[0] > 0
    assert set(y.tolist()) == {"nothing", "beckon", "shoo"}


def test_heldout_accuracy_is_high():
    from sklearn.model_selection import train_test_split

    X, y = build_windows(training_samples(np.random.default_rng(2)))
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.25, random_state=1, stratify=y
    )
    model = GestureModel.train(X_tr, y_tr)
    preds = np.array([model.predict(r)[0] for r in X_te])
    assert (preds == y_te).mean() > 0.9


def test_train_from_dataset_via_csv(tmp_path):
    from gesture_tracker import DatasetRecorder
    from gesture_tracker.training import train_from_dataset

    rng = np.random.default_rng(3)
    path = tmp_path / "ds.csv"
    rec = DatasetRecorder(path)
    for sample in training_samples(rng, n_each=6, n_nothing=12):
        frames = [(i / 30.0, lm) for i, lm in enumerate(sample["landmarks"])]
        rec.record_sample(sample["label"], HandSide(sample["handedness"]), frames)

    model, report = train_from_dataset(path)
    assert model.is_trained
    assert report["n_windows"] > 0
    assert set(report["class_counts"]) <= {"nothing", "beckon", "shoo"}


# -- real-time detection -----------------------------------------------------
def test_beckon_and_shoo_detected_both_hands(trained):
    rng = np.random.default_rng(7)
    for side in (HandSide.RIGHT, HandSide.LEFT):
        beckon = _run(trained, gesture_clip("beckon", side, rng), side)
        shoo = _run(trained, gesture_clip("shoo", side, rng), side)
        assert any(e.type is GestureType.TOWARD_ME for e in beckon), f"{side} beckon"
        assert any(e.type is GestureType.TOWARD_CAMERA for e in shoo), f"{side} shoo"
        # handedness is reported correctly
        assert all(e.handedness is side for e in beckon + shoo)


def test_static_hand_does_not_fire_with_model(trained):
    rng = np.random.default_rng(8)
    static = np.array([make_hand(0.4) + rng.normal(0, 0.012, (21, 3)) for _ in range(90)])
    assert _run(trained, static) == []


def test_idle_clips_produce_no_false_fires(trained):
    rng = np.random.default_rng(9)
    false_fires = 0
    for _ in range(20):
        if _run(trained, gesture_clip("nothing", HandSide.RIGHT, rng)):
            false_fires += 1
    assert false_fires == 0


# -- tracker wiring ----------------------------------------------------------
def test_tracker_defaults_to_single_hand():
    assert GestureTracker().max_hands == 1


def test_tracker_uses_ml_detector_when_model_present(trained):
    tracker = GestureTracker(max_hands=1, model=trained)
    rng = np.random.default_rng(11)
    clip = gesture_clip("beckon", HandSide.RIGHT, rng)
    tracker.process_landmarks(0.0, [HandObservation(HandSide.RIGHT, clip[0])])
    det = tracker._detectors["RIGHT#0"]
    assert isinstance(det, MLHandDetector)


def test_untrained_model_falls_back_to_heuristic():
    # An empty/untrained model must not engage the ML path (Edge case E7).
    tracker = GestureTracker(max_hands=1, model=GestureModel())
    assert tracker.model is None
