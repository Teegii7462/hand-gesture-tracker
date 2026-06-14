"""End-to-end accuracy on a realistic, noisy, continuous session.

This is the synthetic stand-in for the spec's manual 20-rep test (D6): a single
continuous timeline of 10 beckons + 10 shoos with smooth transitions, a forward
palm push on the shoos, and Gaussian landmark noise (~1.2%, in the ballpark of
real MediaPipe jitter). It must detect every rep exactly once with the correct
direction, and noisy idle/hello-wave motion must produce zero false fires (D8).

Real-world accuracy still depends on natural gesture execution + calibration and
must be confirmed on a physical webcam — see the README.
"""

import numpy as np

from gesture_tracker import DetectorConfig, GestureTracker, GestureType
from gesture_tracker.events import HandSide
from gesture_tracker.tracker import HandObservation
from .synthetic import make_hand

NOISE = 0.012
DT = 1.0 / 30.0


def _seg(a, b, n):
    return list(np.linspace(a, b, n))


def _build_session():
    """Return (curls, depths, rep_labels) for a 10-beckon + 10-shoo session."""
    curl, depth, labels = [], [], []

    def add(cs, ds):
        curl.extend(cs)
        depth.extend(ds)

    add(_seg(0.15, 0.15, 15), [0.0] * 15)  # settle, open hand
    for _ in range(10):  # beckons: curl in (active), hold, release, rest
        start = len(curl)
        add(_seg(0.15, 0.70, 9), [0.0] * 9)
        add(_seg(0.70, 0.70, 3), [0.0] * 3)
        add(_seg(0.70, 0.15, 9), [0.0] * 9)
        add(_seg(0.15, 0.15, 8), [0.0] * 8)
        labels.append(("beckon", start))

    add(_seg(0.15, 0.40, 30), [0.0] * 30)  # slow reposition to "ready" (no fire)
    for _ in range(10):  # shoos: extend + palm pushes toward camera, then pull back
        start = len(curl)
        add(_seg(0.40, 0.05, 9), _seg(0.0, -0.25, 9))
        add(_seg(0.05, 0.05, 3), [-0.25] * 3)
        add(_seg(0.05, 0.40, 9), _seg(-0.25, 0.0, 9))
        add(_seg(0.40, 0.40, 8), [0.0] * 8)
        labels.append(("shoo", start))

    return curl, depth, labels


def _run_session(config, seed=0):
    curl, depth, labels = _build_session()
    rng = np.random.default_rng(seed)
    tracker = GestureTracker(config, max_hands=1)
    captured = []
    tracker.on_gesture(captured.append)

    events_at = []  # (frame_index, gesture_type)
    for i, (c, d) in enumerate(zip(curl, depth)):
        before = len(captured)
        hand = make_hand(c) + rng.normal(0, NOISE, (21, 3))
        hand[:, 2] += d
        tracker.process_landmarks(i * DT, [HandObservation(HandSide.RIGHT, hand)])
        for event in captured[before:]:
            events_at.append((i, event.type))

    return events_at, labels, len(curl)


def test_noisy_20_rep_session_all_correct():  # D6 (synthetic stand-in)
    events_at, labels, n = _run_session(DetectorConfig())

    correct = 0
    for idx, (kind, start) in enumerate(labels):
        end = labels[idx + 1][1] if idx + 1 < len(labels) else n
        window = [t for (fi, t) in events_at if start <= fi < end]
        expected = (
            GestureType.TOWARD_ME if kind == "beckon" else GestureType.TOWARD_CAMERA
        )
        if len(window) == 1 and window[0] is expected:
            correct += 1
    assert correct == 20, f"only {correct}/20 reps detected correctly"


def test_noisy_idle_produces_no_false_fires():  # D8
    rng = np.random.default_rng(1)
    tracker = GestureTracker(DetectorConfig())
    seen = []
    tracker.on_gesture(seen.append)
    for i in range(120):  # 4 seconds of a near-still, jittery hand
        hand = make_hand(0.35) + rng.normal(0, NOISE, (21, 3))
        tracker.process_landmarks(i * DT, [HandObservation(HandSide.RIGHT, hand)])
    assert seen == []


def test_noisy_hello_wave_produces_no_false_fires():  # D8 / E9
    rng = np.random.default_rng(2)
    tracker = GestureTracker(DetectorConfig())
    seen = []
    tracker.on_gesture(seen.append)
    for i in range(120):
        x = 0.5 + 0.25 * np.sin(i * 0.45)  # lateral hello wave
        hand = make_hand(0.3, wrist=(x, 0.6, 0.0)) + rng.normal(0, NOISE, (21, 3))
        tracker.process_landmarks(i * DT, [HandObservation(HandSide.RIGHT, hand)])
    assert seen == []
