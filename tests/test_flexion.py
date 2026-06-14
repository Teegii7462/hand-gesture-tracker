"""Flexion metric: monotonicity and invariance (Requirement R2)."""

import numpy as np
import pytest

from gesture_tracker.landmarks import compute_flexion, palm_depth, validate_landmarks
from .synthetic import make_hand


def test_flexion_increases_monotonically_with_curl():
    curls = [0.0, 0.1, 0.25, 0.4, 0.6, 0.8, 1.0]
    flexions = [compute_flexion(make_hand(c)) for c in curls]
    assert flexions == sorted(flexions)
    assert flexions[0] < 0.1  # open hand is near zero
    assert flexions[-1] > 0.5  # fist is strongly flexed


def test_flexion_is_translation_invariant():
    open_at_origin = compute_flexion(make_hand(0.5, wrist=(0.1, 0.1, 0.0)))
    open_shifted = compute_flexion(make_hand(0.5, wrist=(0.9, 0.6, 0.3)))
    assert open_at_origin == pytest.approx(open_shifted, abs=1e-9)


def test_flexion_is_scale_invariant():
    base = make_hand(0.5)
    scaled = base * 3.0  # uniform scaling about the origin
    assert compute_flexion(base) == pytest.approx(compute_flexion(scaled), abs=1e-9)


def test_palm_depth_tracks_z():
    near = palm_depth(make_hand(0.3, wrist=(0.5, 0.5, -0.2)))
    far = palm_depth(make_hand(0.3, wrist=(0.5, 0.5, 0.4)))
    assert near < far


def test_validate_landmarks_rejects_bad_shape():
    with pytest.raises(ValueError):
        validate_landmarks(np.zeros((10, 3)))
    with pytest.raises(ValueError):
        validate_landmarks(np.zeros((21, 2)))
