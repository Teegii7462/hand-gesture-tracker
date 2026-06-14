"""Hand Gesture Tracker — beckon / shoo detection.

A real-time library that detects two dynamic hand gestures from webcam hand
landmarks:

* **beckon** ("come here", fingers curling inward) -> ``GestureType.TOWARD_ME``
* **shoo**   ("go away", fingers/palm pushing outward) -> ``GestureType.TOWARD_CAMERA``

The detection logic is decoupled from MediaPipe/OpenCV: the core operates on a
per-hand flexion time-series, so it can run (and be tested) without a camera.

Public API
----------
* :class:`GestureTracker`     — orchestrates up to two hands, polling + callbacks
* :func:`GestureTracker.process_frame` — feed a raw camera frame (needs MediaPipe)
* :func:`GestureTracker.process_landmarks` — feed extracted landmarks (camera-free)
* :class:`GestureEvent`, :class:`FrameResult`, :class:`HandResult`
* :class:`GestureType`, :class:`HandSide`
* :class:`DetectorConfig`, :data:`DEFAULT_CONFIG`
* :class:`Calibrator`, :class:`DatasetRecorder`
"""

from .events import (
    GestureType,
    HandSide,
    GestureEvent,
    HandResult,
    FrameResult,
)
from .config import DetectorConfig, DEFAULT_CONFIG
from .landmarks import compute_flexion, palm_depth, NUM_LANDMARKS
from .detector import StrokeDetector, HandGestureDetector
from .tracker import GestureTracker, HandObservation
from .calibration import Calibrator
from .dataset import DatasetRecorder, load_dataset
from .features import frame_record, window_features, WINDOW_SIZE, FEATURE_DIM
from .model import GestureModel, LABELS
from .ml_detector import MLHandDetector
from .training import build_windows, train_from_dataset

__all__ = [
    "GestureType",
    "HandSide",
    "GestureEvent",
    "HandResult",
    "FrameResult",
    "DetectorConfig",
    "DEFAULT_CONFIG",
    "compute_flexion",
    "palm_depth",
    "NUM_LANDMARKS",
    "StrokeDetector",
    "HandGestureDetector",
    "GestureTracker",
    "HandObservation",
    "Calibrator",
    "DatasetRecorder",
    "load_dataset",
    "frame_record",
    "window_features",
    "WINDOW_SIZE",
    "FEATURE_DIM",
    "GestureModel",
    "LABELS",
    "MLHandDetector",
    "build_windows",
    "train_from_dataset",
]

__version__ = "0.1.0"
