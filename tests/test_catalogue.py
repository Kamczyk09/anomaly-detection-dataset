"""Catalogue of captures, built from a small fake folder tree."""
import json

import numpy as np
import pytest

from catalogue import build_catalogue, load_catalogue, parse_capture_time, write_catalogue
from pipeline import load_config, render_scene, sample_scene

N = 1_299_200


@pytest.fixture
def cfg():
    cfg = load_config("configs/v1.toml")
    cfg["scene"]["p_normal"] = 0.0
    return cfg


def add_capture(root, band, name, num_samples=N, metadata=None):
    """A fake capture: noise in the real format, plus its .json if metadata is given."""
    (root / band / "bin").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(len(name))
    (rng.standard_normal(2 * num_samples) * 500).astype(np.int32).tofile(
        root / band / "bin" / f"{name}.bin")
    if metadata is not None:
        (root / band / f"{name}.json").write_text(json.dumps(metadata))


def metadata(sampling_frequency=61.44e6, iq_dataform=2):
    return {"sampling_frequency": sampling_frequency, "iq_dataform": iq_dataform,
            "frequency": 886e6}


@pytest.fixture
def rows(tmp_path, cfg):
    add_capture(tmp_path, "27_LTE_1", "IQ_2024-04-19T17-22-10_111471224", metadata=metadata())
    add_capture(tmp_path, "27_LTE_1", "IQ_2024-04-19T17-22-13_5", metadata=metadata())
    add_capture(tmp_path, "31_LTE_1", "IQ_2024-04-20T06-08-48_240683216")     # no .json
    add_capture(tmp_path, "31_LTE_1", "IQ_2024-04-20T06-08-51_1", num_samples=1000)
    add_capture(tmp_path, "51_5G_1", "IQ_2024-05-01T10-00-00_1", metadata=metadata(30.72e6))
    add_capture(tmp_path, "51_5G_1", "IQ_2024-05-01T10-00-03_1", metadata=metadata(iq_dataform=1))
    return {row["source_capture"]: row for row in build_catalogue(tmp_path, cfg)}


def test_band_comes_from_the_folder(rows):
    assert rows["IQ_2024-04-19T17-22-10_111471224.bin"]["band"] == "27_LTE_1"
    assert rows["IQ_2024-04-20T06-08-48_240683216.bin"]["band"] == "31_LTE_1"


def test_usable_captures(rows):
    usable = {name for name, row in rows.items() if row["included"]}
    assert usable == {"IQ_2024-04-19T17-22-10_111471224.bin", "IQ_2024-04-19T17-22-13_5.bin",
                      "IQ_2024-04-20T06-08-48_240683216.bin"}


def test_reasons_for_exclusion(rows):
    assert "too short" in rows["IQ_2024-04-20T06-08-51_1.bin"]["exclude_reason"]
    assert "sample rate" in rows["IQ_2024-05-01T10-00-00_1.bin"]["exclude_reason"]
    assert "sample format" in rows["IQ_2024-05-01T10-00-03_1.bin"]["exclude_reason"]


def test_missing_metadata_is_flagged_but_allowed(rows):
    row = rows["IQ_2024-04-20T06-08-48_240683216.bin"]
    assert row["included"] and not row["has_metadata"] and row["sample_rate_hz"] == ""


def test_capture_time():
    assert parse_capture_time("IQ_2024-04-19T17-22-10_111471224") == "2024-04-19T17:22:10.111471224"
    assert parse_capture_time("IQ_2024-04-19T17-22-13_5") == "2024-04-19T17:22:13.000000005"
    assert parse_capture_time("something_else") == ""


def test_csv_round_trip_keeps_only_usable(rows, tmp_path):
    write_catalogue(list(rows.values()), tmp_path / "catalogue.csv")
    captures = load_catalogue(tmp_path / "catalogue.csv")
    assert len(captures) == 3 and all(row["included"] == "True" for row in captures)


def test_random_sample_says_where_its_background_comes_from(rows, tmp_path, cfg):
    write_catalogue(list(rows.values()), tmp_path / "catalogue.csv")
    captures = load_catalogue(tmp_path / "catalogue.csv")
    usable = {row["source_capture"]: row["band"] for row in captures}
    drawn = {sample_scene(i, captures, cfg, 0)["source_capture"] for i in range(30)}
    assert drawn == set(usable)                  # every usable capture, and nothing else
    sample = render_scene(sample_scene(0, captures, cfg, 0), cfg)
    assert usable[sample["source_capture"]] == sample["band"]
