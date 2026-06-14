"""Tracker orchestration: multi-hand, polling, callbacks, edge cases.

Covers R1, R5, R7, R8 and edge cases E1, E5, E6, E8, E9, E10.
"""

import numpy as np
import pytest

from gesture_tracker import (
    DetectorConfig,
    FrameResult,
    GestureTracker,
    GestureType,
    HandObservation,
)
from gesture_tracker.events import HandSide
from .synthetic import (
    beckon_curls,
    shoo_curls,
    observations_from_curls,
    make_hand,
)


def _run(tracker, frames):
    results = []
    for t, obs in frames:
        results.append(tracker.process_landmarks(t, obs))
    return results


def test_process_landmarks_returns_frameresult():  # R7
    tracker = GestureTracker(DetectorConfig())
    frames = observations_from_curls(beckon_curls())
    results = _run(tracker, frames)
    assert all(isinstance(r, FrameResult) for r in results)
    fired = [e for r in results for e in r.events]
    assert len(fired) == 1
    assert fired[0].type is GestureType.TOWARD_ME


def test_callback_fires_once_per_event():  # R8
    tracker = GestureTracker(DetectorConfig())
    seen = []
    tracker.on_gesture(seen.append)
    _run(tracker, observations_from_curls(beckon_curls()))
    assert len(seen) == 1
    assert seen[0].type is GestureType.TOWARD_ME


def test_on_gesture_usable_as_decorator():
    tracker = GestureTracker(DetectorConfig())
    seen = []

    @tracker.on_gesture
    def _handler(ev):
        seen.append(ev)

    _run(tracker, observations_from_curls(beckon_curls()))
    assert len(seen) == 1


def test_no_hands_yields_empty_result_no_events():  # E1
    tracker = GestureTracker(DetectorConfig())
    result = tracker.process_landmarks(0.0, [])
    assert isinstance(result, FrameResult)
    assert result.hands == []
    assert result.events == []


def test_two_hands_fire_independently():  # R5 + E6
    tracker = GestureTracker(DetectorConfig(), max_hands=2)
    left = observations_from_curls(beckon_curls(), handedness=HandSide.LEFT)
    right = observations_from_curls(shoo_curls(), handedness=HandSide.RIGHT)
    seen = []
    tracker.on_gesture(seen.append)
    n = min(len(left), len(right))
    for i in range(n):
        t = left[i][0]
        obs = left[i][1] + right[i][1]  # both hands in the same frame
        tracker.process_landmarks(t, obs)

    by_side = {e.handedness: e for e in seen}
    assert by_side[HandSide.LEFT].type is GestureType.TOWARD_ME
    assert by_side[HandSide.RIGHT].type is GestureType.TOWARD_CAMERA
    # independent, stable indices
    assert by_side[HandSide.LEFT].hand_index != by_side[HandSide.RIGHT].hand_index


def test_low_confidence_is_gated_no_event():  # E8
    tracker = GestureTracker(DetectorConfig())
    frames = observations_from_curls(beckon_curls(), tracking_confidence=0.2)
    results = _run(tracker, frames)
    assert all(r.events == [] for r in results)
    # hand still surfaced for observability, with NaN flexion
    last_hand = results[-1].hands[0]
    assert np.isnan(last_hand.flexion)


def test_hello_wave_does_not_fire():  # E9
    tracker = GestureTracker(DetectorConfig())
    # constant curl, hand translates side to side -> flexion invariant
    seen = []
    tracker.on_gesture(seen.append)
    for i in range(40):
        x = 0.5 + 0.3 * np.sin(i * 0.5)
        hand = make_hand(0.3, wrist=(x, 0.6, 0.0))
        tracker.process_landmarks(i / 30, [HandObservation(HandSide.RIGHT, hand)])
    assert seen == []


def test_reentry_after_gap_resets_state():  # E5
    tracker = GestureTracker(DetectorConfig(), reset_gap_seconds=0.4)
    seen = []
    tracker.on_gesture(seen.append)
    # present at low curl, then a long absence, then reappear already curled
    for i in range(4):
        tracker.process_landmarks(i / 30, [HandObservation(HandSide.RIGHT, make_hand(0.1))])
    # gap of 1s, then a sudden high-curl reading (would look like a fast curl
    # without a reset)
    for j in range(6):
        t = 1.0 + j / 30
        tracker.process_landmarks(t, [HandObservation(HandSide.RIGHT, make_hand(0.85))])
    assert seen == []


def test_edge_landmarks_do_not_crash():  # E10
    tracker = GestureTracker(DetectorConfig())
    for i, c in enumerate(beckon_curls()):
        hand = make_hand(c, wrist=(1.6, -0.4, 0.0))  # partly outside the frame
        result = tracker.process_landmarks(i / 30, [HandObservation(HandSide.RIGHT, hand)])
        assert isinstance(result, FrameResult)


def test_max_hands_limit_respected():
    tracker = GestureTracker(DetectorConfig(), max_hands=1)
    obs = [
        HandObservation(HandSide.LEFT, make_hand(0.3)),
        HandObservation(HandSide.RIGHT, make_hand(0.3)),
    ]
    result = tracker.process_landmarks(0.0, obs)
    assert len(result.hands) == 1


def test_reset_clears_state():
    tracker = GestureTracker(DetectorConfig())
    _run(tracker, observations_from_curls(beckon_curls())[:5])
    tracker.reset()
    seen = []
    tracker.on_gesture(seen.append)
    _run(tracker, observations_from_curls(beckon_curls()))
    assert len(seen) == 1
