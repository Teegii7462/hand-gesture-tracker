"""Core stroke detection: classification, confidence, debounce (R3, R4, R6)."""

from gesture_tracker import DetectorConfig, GestureType, StrokeDetector
from gesture_tracker.detector import HandGestureDetector
from gesture_tracker.events import HandSide
from .synthetic import (
    beckon_curls,
    shoo_curls,
    still_curls,
    curl_ramp,
    make_hand,
)


def _feed_flexion(detector, curls, dt=1 / 30):
    """Feed a curl series straight into a StrokeDetector via flexion proxy."""
    from gesture_tracker.landmarks import compute_flexion

    events = []
    for i, c in enumerate(curls):
        out = detector.update(i * dt, compute_flexion(make_hand(c)))
        if out is not None:
            events.append(out)
    return events


def test_beckon_fires_toward_me():
    det = StrokeDetector(DetectorConfig())
    events = _feed_flexion(det, beckon_curls())
    assert len(events) == 1
    assert events[0][0] is GestureType.TOWARD_ME


def test_shoo_fires_toward_camera():
    det = StrokeDetector(DetectorConfig())
    events = _feed_flexion(det, shoo_curls())
    assert len(events) == 1
    assert events[0][0] is GestureType.TOWARD_CAMERA


def test_still_hand_never_fires():  # Edge case E2
    det = StrokeDetector(DetectorConfig())
    events = _feed_flexion(det, still_curls(40, curl=0.3))
    assert events == []


def test_subthreshold_motion_does_not_fire():  # Edge case E3
    det = StrokeDetector(DetectorConfig())
    # tiny wiggle around 0.3 — below curl_delta_threshold
    events = _feed_flexion(det, [0.30, 0.33, 0.30, 0.33, 0.31] * 4)
    assert events == []


def test_confidence_in_unit_range():
    det = StrokeDetector(DetectorConfig())
    events = _feed_flexion(det, beckon_curls())
    assert 0.0 <= events[0][1] <= 1.0


def test_stronger_stroke_has_higher_confidence():
    weak = StrokeDetector(DetectorConfig())
    strong = StrokeDetector(DetectorConfig())
    weak_ev = _feed_flexion(weak, curl_ramp(0.15, 0.45, 8) + curl_ramp(0.45, 0.15, 8))
    strong_ev = _feed_flexion(strong, curl_ramp(0.05, 0.95, 8) + curl_ramp(0.95, 0.05, 8))
    assert strong_ev[0][1] >= weak_ev[0][1]


def test_single_stroke_fires_once_then_debounces():  # R4 + E4
    det = StrokeDetector(DetectorConfig())
    # one long sustained curl held at the top: must fire exactly once
    curls = curl_ramp(0.08, 0.85, 10) + still_curls(20, 0.85)
    events = _feed_flexion(det, curls)
    assert len(events) == 1


def test_repeated_beckons_fire_once_each_after_reset():  # R4
    det = StrokeDetector(DetectorConfig())
    one = beckon_curls()
    # two full beckon cycles back to back
    events = _feed_flexion(det, one + one + one)
    assert len(events) == 3
    assert all(e[0] is GestureType.TOWARD_ME for e in events)


def test_hand_gesture_detector_builds_event_with_metadata():  # R6
    det = HandGestureDetector(HandSide.LEFT, 7, DetectorConfig())
    fired = None
    for i, c in enumerate(beckon_curls()):
        ev = det.update(i / 30, make_hand(c, handedness=HandSide.LEFT))
        if ev is not None:
            fired = ev
    assert fired is not None
    assert fired.handedness is HandSide.LEFT
    assert fired.hand_index == 7
    assert fired.type is GestureType.TOWARD_ME
    assert 0.0 <= fired.confidence <= 1.0


def _feed_raw(detector, samples):
    """Feed explicit ``(timestamp, flexion)`` pairs straight to the detector."""
    events = []
    for t, f in samples:
        out = detector.update(t, f)
        if out is not None:
            events.append((t, out[0]))
    return events


def test_slow_beckon_does_not_fire_false_shoo():  # accuracy: correct direction
    det = StrokeDetector(DetectorConfig())
    # quick inward curl (beckon), then a relaxed (~0.5s) return back to open
    curls = curl_ramp(0.10, 0.80, 8) + curl_ramp(0.80, 0.10, 15)
    events = _feed_flexion(det, curls)
    types = [e[0] for e in events]
    assert GestureType.TOWARD_ME in types
    assert GestureType.TOWARD_CAMERA not in types


def test_opposite_gesture_allowed_after_window():
    det = StrokeDetector(DetectorConfig())
    samples = []
    # fast curl 0.1 -> 0.6 (beckon)
    for i, f in enumerate([0.10, 0.225, 0.35, 0.475, 0.60]):
        samples.append((i * 0.05, f))
    # hold ~0.6 for ~1s (well past the opposite-cooldown window)
    for j in range(20):
        samples.append((0.25 + j * 0.05, 0.60))
    # fast extend 0.6 -> 0.1 (shoo)
    for k, f in enumerate([0.475, 0.35, 0.225, 0.10]):
        samples.append((1.30 + k * 0.05, f))

    events = _feed_raw(det, samples)
    types = [e[1] for e in events]
    assert GestureType.TOWARD_ME in types
    assert GestureType.TOWARD_CAMERA in types


def test_history_is_maintained_and_bounded():  # R2
    cfg = DetectorConfig(history_seconds=0.2)
    det = StrokeDetector(cfg)
    from gesture_tracker.landmarks import compute_flexion

    for i in range(60):  # 2 seconds at 30 fps
        det.update(i / 30, compute_flexion(make_hand(0.3)))
    hist = det.history
    assert len(hist) > 0
    span = hist[-1][0] - hist[0][0]
    assert span <= cfg.history_seconds + 1e-6  # trimmed to the window


def test_non_monotonic_timestamps_are_ignored():
    det = StrokeDetector(DetectorConfig())
    assert det.update(1.0, 0.1) is None
    assert det.update(0.5, 0.9) is None  # time went backwards -> ignored, no crash
