"""Dataset recording round-trips labeled samples (R10, C4)."""

import csv

import numpy as np
import pytest

from gesture_tracker import DatasetRecorder, GestureType
from gesture_tracker.dataset import HEADER, LABELS, load_dataset
from gesture_tracker.events import HandSide
from .synthetic import beckon_curls, make_hand


def _frames(curls):
    return [(i / 30, make_hand(c)) for i, c in enumerate(curls)]


def test_record_and_reload_sample(tmp_path):
    path = tmp_path / "ds.csv"
    rec = DatasetRecorder(path)
    sid = rec.record_sample(GestureType.TOWARD_ME, HandSide.RIGHT, _frames(beckon_curls()))
    assert sid == 0

    samples = load_dataset(path)
    assert len(samples) == 1
    s = samples[0]
    assert s["label"] == "beckon"
    assert s["handedness"] == "RIGHT"
    assert s["landmarks"].shape == (len(beckon_curls()), 21, 3)


def test_multiple_samples_get_distinct_ids(tmp_path):
    path = tmp_path / "ds.csv"
    rec = DatasetRecorder(path)
    rec.record_sample("beckon", HandSide.RIGHT, _frames(beckon_curls()))
    rec.record_sample("shoo", HandSide.LEFT, _frames(beckon_curls()))
    rec.record_sample("nothing", HandSide.RIGHT, _frames(beckon_curls()))
    samples = load_dataset(path)
    assert [s["sample_id"] for s in samples] == [0, 1, 2]
    assert [s["label"] for s in samples] == ["beckon", "shoo", "nothing"]


def test_appends_across_recorder_instances(tmp_path):
    path = tmp_path / "ds.csv"
    DatasetRecorder(path).record_sample("beckon", HandSide.RIGHT, _frames(beckon_curls()))
    # new recorder over the same file must continue ids, not overwrite
    DatasetRecorder(path).record_sample("shoo", HandSide.LEFT, _frames(beckon_curls()))
    samples = load_dataset(path)
    assert [s["sample_id"] for s in samples] == [0, 1]


def test_header_is_documented_schema(tmp_path):
    path = tmp_path / "ds.csv"
    DatasetRecorder(path)  # writes header on creation
    with path.open() as fh:
        header = next(csv.reader(fh))
    assert header == HEADER
    assert header[:5] == ["sample_id", "label", "frame_idx", "timestamp", "handedness"]
    assert len(header) == 5 + 21 * 3


def test_invalid_label_rejected(tmp_path):
    rec = DatasetRecorder(tmp_path / "ds.csv")
    with pytest.raises(ValueError):
        rec.start_sample("waving", HandSide.RIGHT)


def test_all_documented_labels_accepted(tmp_path):
    rec = DatasetRecorder(tmp_path / "ds.csv")
    for label in LABELS:
        sid = rec.record_sample(label, HandSide.RIGHT, _frames(beckon_curls()[:3]))
        assert isinstance(sid, int)
