"""Feature extraction: invariances and window aggregation (R2)."""

import numpy as np
import pytest

from gesture_tracker.events import HandSide
from gesture_tracker.features import (
    FEATURE_DIM,
    POSE_DIM,
    WINDOW_SIZE,
    frame_record,
    window_features,
)
from .synthetic import make_hand


def test_pose_vector_has_expected_dim():
    pose, wrist = frame_record(make_hand(0.4), HandSide.RIGHT)
    assert pose.shape == (POSE_DIM,)
    assert wrist.shape == (3,)


def test_pose_is_translation_and_scale_invariant():
    a, _ = frame_record(make_hand(0.5, wrist=(0.2, 0.2, 0.0)), HandSide.RIGHT)
    b, _ = frame_record(make_hand(0.5, wrist=(0.8, 0.7, 0.3)), HandSide.RIGHT)
    assert np.allclose(a, b, atol=1e-6)
    scaled, _ = frame_record(make_hand(0.5) * 2.5, HandSide.RIGHT)
    assert np.allclose(a, scaled, atol=1e-6)


def test_left_and_right_same_shape_map_to_same_features():
    # A right hand and a left hand making the same curl should match after the
    # handedness normalization (mirror).
    right, _ = frame_record(make_hand(0.6, handedness=HandSide.RIGHT), HandSide.RIGHT)
    left, _ = frame_record(make_hand(0.6, handedness=HandSide.LEFT), HandSide.LEFT)
    assert np.allclose(right, left, atol=1e-6)


def test_window_features_dim():
    poses = np.zeros((WINDOW_SIZE, POSE_DIM))
    wrists = np.zeros((WINDOW_SIZE, 3))
    feats = window_features(poses, wrists)
    assert feats.shape == (FEATURE_DIM,)


def test_static_window_has_near_zero_variance_features():
    # A perfectly still hand -> the std block of the feature vector is ~0, which
    # is the signal the model uses to call it "nothing".
    pose, wrist = frame_record(make_hand(0.4), HandSide.RIGHT)
    poses = np.repeat(pose[None, :], WINDOW_SIZE, axis=0)
    wrists = np.repeat(wrist[None, :], WINDOW_SIZE, axis=0)
    feats = window_features(poses, wrists)
    std_block = feats[POSE_DIM:2 * POSE_DIM]
    assert np.allclose(std_block, 0.0, atol=1e-9)
