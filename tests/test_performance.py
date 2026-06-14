"""Throughput of the pure detection core (supports D9).

This measures the library's own per-frame cost, which must be a negligible
fraction of a real-time budget. End-to-end FPS including MediaPipe inference must
still be confirmed on real hardware with a webcam.
"""

import time

from gesture_tracker import DetectorConfig, GestureTracker
from gesture_tracker.events import HandSide
from gesture_tracker.tracker import HandObservation
from .synthetic import make_hand


def test_core_throughput_far_exceeds_realtime():
    tracker = GestureTracker(DetectorConfig(), max_hands=2)
    # pre-build two-hand frames so we time detection, not numpy allocation
    frames = []
    for i in range(2000):
        c = 0.1 + 0.7 * (i % 16) / 16
        frames.append(
            [
                HandObservation(HandSide.LEFT, make_hand(c, handedness=HandSide.LEFT)),
                HandObservation(HandSide.RIGHT, make_hand(c, handedness=HandSide.RIGHT)),
            ]
        )

    start = time.perf_counter()
    for i, obs in enumerate(frames):
        tracker.process_landmarks(i / 30, obs)
    elapsed = time.perf_counter() - start

    fps = len(frames) / elapsed
    # Pure logic should clear hundreds of FPS even for two hands.
    assert fps > 200, f"core throughput too low: {fps:.0f} fps"
