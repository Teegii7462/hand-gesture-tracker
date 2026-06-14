"""Depth (Z) is a secondary cue for shoo and never flips the gesture type (R3)."""

from gesture_tracker import DetectorConfig, GestureTracker, GestureType
from gesture_tracker.events import HandSide
from .synthetic import beckon_curls, shoo_curls, observations_from_curls


def _fire(curls, depths=None, handedness=HandSide.RIGHT):
    tracker = GestureTracker(DetectorConfig())
    seen = []
    tracker.on_gesture(seen.append)
    for t, obs in observations_from_curls(curls, depths=depths, handedness=handedness):
        tracker.process_landmarks(t, obs)
    return seen


def test_palm_toward_camera_reinforces_shoo_confidence():
    curls = shoo_curls()
    # palm pushes toward the lens (z decreases) during the extend stroke
    n = len(curls)
    toward = [(-0.3) * (i / n) for i in range(n)]
    flat = [0.0] * n

    with_depth = _fire(curls, depths=toward)
    without_depth = _fire(curls, depths=flat)

    assert with_depth[0].type is GestureType.TOWARD_CAMERA
    assert without_depth[0].type is GestureType.TOWARD_CAMERA
    assert with_depth[0].confidence >= without_depth[0].confidence


def test_depth_does_not_flip_beckon():
    curls = beckon_curls()
    n = len(curls)
    toward = [(-0.3) * (i / n) for i in range(n)]
    fired = _fire(curls, depths=toward)
    # even with palm moving toward camera, an inward curl is still a beckon
    assert fired[0].type is GestureType.TOWARD_ME
