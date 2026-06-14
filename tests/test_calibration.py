"""Calibration: tuning improves sensitivity, profile round-trips (R9, E7, D6)."""

import pytest

from gesture_tracker import Calibrator, DetectorConfig, GestureTracker, GestureType
from gesture_tracker.calibration import (
    load_config,
    load_profile,
    save_profile,
)
from gesture_tracker.landmarks import compute_flexion
from .synthetic import (
    beckon_curls,
    shoo_curls,
    gentle_beckon_curls,
    observations_from_curls,
    make_hand,
)


def _flexion_series(curls, dt=1 / 30):
    return [(i * dt, compute_flexion(make_hand(c))) for i, c in enumerate(curls)]


def _fires(config, curls):
    tracker = GestureTracker(config)
    seen = []
    tracker.on_gesture(seen.append)
    for t, obs in observations_from_curls(curls):
        tracker.process_landmarks(t, obs)
    return seen


def test_tuning_lowers_thresholds_for_gentle_user():  # R9
    cal = Calibrator()
    for _ in range(5):
        cal.add_rep(GestureType.TOWARD_ME, _flexion_series(gentle_beckon_curls()))
        cal.add_rep(GestureType.TOWARD_CAMERA, _flexion_series(shoo_curls()))
    tuned = cal.tune()
    default = DetectorConfig()
    assert tuned.curl_delta_threshold < default.curl_delta_threshold


def test_gentle_gesture_fires_only_after_calibration():  # D6
    default = DetectorConfig()
    assert _fires(default, gentle_beckon_curls()) == []  # too gentle for defaults

    cal = Calibrator()
    for _ in range(6):
        cal.add_rep(GestureType.TOWARD_ME, _flexion_series(gentle_beckon_curls()))
    tuned = cal.tune()
    fired = _fires(tuned, gentle_beckon_curls())
    assert len(fired) == 1
    assert fired[0].type is GestureType.TOWARD_ME


def test_calibration_never_reduces_sensitivity_below_default():
    cal = Calibrator()
    # huge, exaggerated reps -> would compute a high threshold, but it is capped
    for _ in range(4):
        cal.add_rep(GestureType.TOWARD_ME, _flexion_series(beckon_curls()))
    tuned = cal.tune()
    default = DetectorConfig()
    assert tuned.curl_delta_threshold <= default.curl_delta_threshold
    assert tuned.speed_threshold <= default.speed_threshold


def test_profile_round_trip(tmp_path):
    cal = Calibrator()
    for _ in range(4):
        cal.add_rep(GestureType.TOWARD_ME, _flexion_series(gentle_beckon_curls()))
    path = tmp_path / "profile.json"
    saved = cal.save(path)
    loaded = load_config(path)
    assert loaded.curl_delta_threshold == pytest.approx(saved.curl_delta_threshold)
    assert loaded.speed_threshold == pytest.approx(saved.speed_threshold)
    _config, meta = load_profile(path)
    assert meta["rep_count"] == 4


def test_save_profile_writes_file(tmp_path):
    path = tmp_path / "nested" / "p.json"
    save_profile(path, DetectorConfig(), {"note": "x"})
    assert path.exists()
    assert load_config(path).curl_delta_threshold == DetectorConfig().curl_delta_threshold


def test_missing_profile_falls_back_to_defaults():  # E7
    from demo import load_profile_config

    config = load_profile_config("definitely_missing_profile_12345.json")
    assert isinstance(config, DetectorConfig)
    assert config.curl_delta_threshold == DetectorConfig().curl_delta_threshold


def test_tune_with_no_reps_raises():
    with pytest.raises(ValueError):
        Calibrator().tune()
