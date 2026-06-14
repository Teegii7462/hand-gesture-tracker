"""Import/API smoke tests, plus an optional real-MediaPipe path check."""

import numpy as np
import pytest


def test_public_api_surface():
    import gesture_tracker as gt

    for name in [
        "GestureType", "HandSide", "GestureEvent", "HandResult", "FrameResult",
        "DetectorConfig", "DEFAULT_CONFIG", "GestureTracker", "HandObservation",
        "Calibrator", "DatasetRecorder", "compute_flexion",
    ]:
        assert hasattr(gt, name), f"missing public export: {name}"


def test_demo_cli_parses_flags():
    import demo

    args = demo.build_parser().parse_args([])
    assert args.window is True and args.console is True

    args = demo.build_parser().parse_args(["--no-window", "--no-console", "--calibrate"])
    assert args.window is False and args.console is False and args.calibrate is True


def test_camera_module_imports_without_camera():
    # Importing must not require constructing MediaPipe (deps are lazy in __init__).
    import gesture_tracker.camera as cam

    assert hasattr(cam, "MediaPipeHandSource")


def test_mediapipe_path_runs_on_blank_frame():
    """End-to-end through real MediaPipe: a blank frame yields no hands, no crash."""
    pytest.importorskip("cv2")
    pytest.importorskip("mediapipe")
    from gesture_tracker import GestureTracker

    tracker = GestureTracker(max_hands=2)
    blank = np.zeros((480, 640, 3), dtype=np.uint8)
    result = tracker.process_frame(blank, timestamp=0.0)
    assert result.hands == []
    assert result.events == []
    tracker.close()
