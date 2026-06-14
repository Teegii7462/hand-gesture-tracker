"""Config immutability/serialization and event invariants."""

import numpy as np
import pytest

from gesture_tracker import (
    DEFAULT_CONFIG,
    DetectorConfig,
    GestureEvent,
    GestureType,
    HandResult,
    FrameResult,
)
from gesture_tracker.events import HandSide


def test_config_round_trips_through_dict():
    cfg = DetectorConfig(curl_delta_threshold=0.2, speed_threshold=0.4)
    assert DetectorConfig.from_dict(cfg.to_dict()) == cfg


def test_config_ignores_unknown_keys():
    data = DEFAULT_CONFIG.to_dict()
    data["some_future_field"] = 123
    cfg = DetectorConfig.from_dict(data)
    assert cfg == DEFAULT_CONFIG


def test_config_replace_is_immutable():
    cfg = DetectorConfig()
    updated = cfg.replace(cooldown_seconds=2.0)
    assert updated.cooldown_seconds == 2.0
    assert cfg.cooldown_seconds != 2.0  # original untouched
    assert updated is not cfg


def test_config_is_frozen():
    with pytest.raises(Exception):
        DEFAULT_CONFIG.curl_delta_threshold = 0.9  # type: ignore[misc]


def test_gesture_event_rejects_out_of_range_confidence():
    with pytest.raises(ValueError):
        GestureEvent(GestureType.TOWARD_ME, 1.5, HandSide.LEFT, 0, 0.0)
    with pytest.raises(ValueError):
        GestureEvent(GestureType.TOWARD_ME, -0.1, HandSide.LEFT, 0, 0.0)


def test_frameresult_events_collects_fired_hands():
    ev = GestureEvent(GestureType.TOWARD_CAMERA, 0.7, HandSide.RIGHT, 1, 0.0)
    hand_fired = HandResult(HandSide.RIGHT, 1, np.zeros((21, 3)), 0.3, 1.0, ev)
    hand_idle = HandResult(HandSide.LEFT, 0, np.zeros((21, 3)), 0.3, 1.0, None)
    fr = FrameResult(0.0, [hand_idle, hand_fired])
    assert fr.events == [ev]
