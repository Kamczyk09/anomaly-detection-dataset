"""The time split: no recording in two parts, order in time, and a gap at the borders."""
from datetime import datetime, timedelta

import pytest

from split import capture_time, split_catalogue

START = datetime(2024, 4, 19, 12, 0, 0)
GAP = timedelta(minutes=5)


@pytest.fixture
def parts():
    """Two bands with 1000 recordings each, one every 20 seconds, given in the wrong order."""
    rows = [{"band": band, "source_capture": f"{band}_{i}",
             "capture_time": (START + timedelta(seconds=20 * i)).isoformat() + ".000000000"}
            for band in ("a", "b") for i in reversed(range(1000))]
    return split_catalogue(rows, 0.1, 0.2, GAP)


def test_no_recording_is_in_two_parts(parts):
    names = [row["source_capture"] for part in parts.values() for row in part]
    assert len(names) == len(set(names))


def test_shares(parts):
    assert len(parts["test"]) == 400                    # 20% of both bands, nothing lost
    assert 1350 < len(parts["train"]) <= 1400           # 70% minus the gap
    assert 150 < len(parts["val"]) <= 200


def test_parts_follow_in_time_with_a_gap(parts):
    for band in ("a", "b"):
        times = {name: [capture_time(r) for r in part if r["band"] == band]
                 for name, part in parts.items()}
        assert max(times["train"]) + GAP < min(times["val"])
        assert max(times["val"]) + GAP < min(times["test"])
