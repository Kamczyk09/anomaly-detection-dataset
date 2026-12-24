"""render.py: the dataset on disk must hold exactly what render_scene computes, whatever the
number of workers and however often the run was interrupted."""
import copy
import csv
import json

import numpy as np
import pytest

from pipeline import load_config, render_scene
from spectrogram import db_to_stored
from render import prepare_output, render_dataset, render_shards, shard_folder
from scenes import sample_scenes, write_scenes

FILES = ["images.npy", "masks.npy", "instances.npy", "samples.csv", "anomalies.csv"]


@pytest.fixture(scope="module")
def inputs(tmp_path_factory):
    """7 scenes (some normal) on fake captures, and a config with shards of 2 samples."""
    root = tmp_path_factory.mktemp("render")
    captures = []
    for i in range(2):
        path = root / f"IQ_{i}.bin"
        rng = np.random.default_rng(i)
        (rng.standard_normal(2 * 1_300_000) * 500).astype(np.int32).tofile(path)
        captures.append({"source_capture": path.name, "band": f"band_{i}", "path": str(path)})
    text = open("configs/v1.toml").read()
    text = text.replace("p_normal = 0.5", "p_normal = 0.4").replace("shard_size = 200",
                                                                     "shard_size = 2")
    config_path = root / "config.toml"
    config_path.write_text(text)
    cfg = load_config(config_path)
    cfg["scene"]["band_weights"] = {"band_0": 1.0, "band_1": 1.0}
    scenes = sample_scenes(7, captures, cfg, 0)
    assert any(not s["anomalies"] for s in scenes) and any(s["anomalies"] for s in scenes)
    scenes_path = root / "scenes.jsonl"
    write_scenes(scenes, scenes_path)
    return {"root": root, "scenes_path": scenes_path, "config_path": config_path, "cfg": cfg,
            "scenes": scenes}


@pytest.fixture(scope="module")
def built(inputs):
    """The dataset rendered in one go with one worker, and what render_scene gives directly."""
    out = inputs["root"] / "one_worker"
    report = render_dataset(inputs["scenes_path"], inputs["config_path"], out, workers=1)
    return {"out": out, "report": report,
            "expected": [render_scene(s, inputs["cfg"]) for s in inputs["scenes"]]}


def read_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def assert_same_files(a, b):
    for name in FILES:
        assert (a / name).read_bytes() == (b / name).read_bytes(), name


def test_all_files_are_there_and_shards_are_gone(built):
    names = {p.name for p in built["out"].iterdir()}
    assert names == set(FILES) | {"scenes.jsonl", "config.toml", "build_report.json", "report"}


def test_arrays_hold_the_rendered_samples(built):
    images = np.load(built["out"] / "images.npy")
    masks = np.load(built["out"] / "masks.npy")
    instances = np.load(built["out"] / "instances.npy")
    assert images.shape == (7, 400, 400) and images.dtype == np.uint16
    for i, sample in enumerate(built["expected"]):
        assert np.array_equal(images[i], db_to_stored(sample["image_db"], np.uint16))
        assert np.array_equal(masks[i], sample["semantic_mask"])
        assert np.array_equal(instances[i], sample["instance_mask"])


def test_samples_csv(built):
    rows = read_csv(built["out"] / "samples.csv")
    assert [int(r["array_index"]) for r in rows] == list(range(7))
    for row, sample in zip(rows, built["expected"]):
        assert int(row["sample_id"]) == sample["sample_id"]
        assert row["is_normal"] == str(sample["is_normal"])
        assert int(row["num_anomalies"]) == len(sample["anomalies"])


def test_anomaly_rows_give_back_the_scene(built, inputs):
    rows = read_csv(built["out"] / "anomalies.csv")
    assert len(rows) == sum(len(s["anomalies"]) for s in inputs["scenes"])
    by_sample = {s["sample_id"]: s for s in inputs["scenes"]}
    for row in rows:
        original = by_sample[int(row["sample_id"])]["anomalies"][int(row["anomaly_index"])]
        rebuilt = {"type": row["type"], "isr": float(row["isr"]), **json.loads(row["params_json"])}
        assert rebuilt == original


def test_instances_match_the_anomaly_rows(built):
    instances = np.load(built["out"] / "instances.npy")
    masks = np.load(built["out"] / "masks.npy")
    for row in read_csv(built["out"] / "anomalies.csv"):
        pixels = instances[int(row["sample_id"])] == int(row["anomaly_index"]) + 1
        assert np.all(masks[int(row["sample_id"])][pixels] == int(row["class_id"]))
        if row["visible"] == "True" and pixels.any():
            ys, xs = np.nonzero(pixels)
            assert int(row["x0"]) <= xs.min() and xs.max() <= int(row["x1"])
            assert int(row["y0"]) <= ys.min() and ys.max() <= int(row["y1"])


def test_report_counts(built):
    report = json.load(open(built["out"] / "build_report.json"))
    assert report["num_samples"] == 7 and report["shard_size"] == 2
    assert report["num_normal"] == sum(s["is_normal"] for s in built["expected"])
    assert report["num_anomalies"] == sum(len(s["anomalies"]) for s in built["expected"])
    assert report["num_visible_anomalies"] == sum(
        a["visible"] for s in built["expected"] for a in s["anomalies"])


def test_more_workers_give_the_same_dataset(built, inputs):
    out = inputs["root"] / "three_workers"
    render_dataset(inputs["scenes_path"], inputs["config_path"], out, workers=3)
    assert_same_files(built["out"], out)


def test_interrupted_run_continues_to_the_same_dataset(built, inputs):
    out = inputs["root"] / "interrupted"
    prepare_output(inputs["scenes_path"], inputs["config_path"], out)
    render_shards(out, inputs["scenes"], inputs["cfg"], [1, 3], workers=1)   # some shards done
    half_written = shard_folder(out, 2).with_name("shard_00002.tmp")        # one cut off
    half_written.mkdir()
    (half_written / "images.npy").write_bytes(b"broken")
    render_dataset(inputs["scenes_path"], inputs["config_path"], out, workers=2)
    assert_same_files(built["out"], out)


def test_second_run_on_the_same_folder_is_refused(inputs):
    out = inputs["root"] / "busy"
    out.mkdir()
    (out / "render.lock").write_text("12345")          # another run is working here
    with pytest.raises(RuntimeError):
        render_dataset(inputs["scenes_path"], inputs["config_path"], out)
    assert (out / "render.lock").read_text() == "12345"  # the other run's lock is left alone


def test_lock_is_removed_after_an_error(inputs, tmp_path):
    out = inputs["root"] / "error"
    other = tmp_path / "other.jsonl"
    write_scenes(inputs["scenes"][:3], other)
    prepare_output(inputs["scenes_path"], inputs["config_path"], out)
    with pytest.raises(ValueError):
        render_dataset(other, inputs["config_path"], out)
    assert not (out / "render.lock").exists()


def test_finished_dataset_is_not_rendered_again(built, inputs):
    with pytest.raises(FileExistsError):
        render_dataset(inputs["scenes_path"], inputs["config_path"], built["out"])


def test_cannot_continue_with_other_scenes(inputs, tmp_path):
    out = inputs["root"] / "mixed"
    prepare_output(inputs["scenes_path"], inputs["config_path"], out)
    other = tmp_path / "other.jsonl"
    write_scenes(inputs["scenes"][:3], other)
    with pytest.raises(ValueError):
        render_dataset(other, inputs["config_path"], out)


def test_report_is_written_with_figures(built):
    names = {p.name for p in (built["out"] / "report").iterdir()}
    assert {"REPORT.md", "report.json", "examples.png", "visibility_vs_isr.png"} <= names
    assert "## Classes" in (built["out"] / "report" / "REPORT.md").read_text()


def test_report_numbers_match_the_files(built):
    stats = json.load(open(built["out"] / "report" / "report.json"))
    samples = read_csv(built["out"] / "samples.csv")
    rows = read_csv(built["out"] / "anomalies.csv")
    masks = np.load(built["out"] / "masks.npy")
    assert stats["images"]["normal"] == sum(r["is_normal"] == "True" for r in samples)
    assert stats["anomalies"]["total"] == len(rows)
    assert stats["anomalies"]["visible"] == sum(r["visible"] == "True" for r in rows)
    assert stats["pixels"]["anomalous_share_all_images"] == pytest.approx(
        np.count_nonzero(masks) / masks.size)
    assert sum(b["count"] for b in stats["isr"]) == len(rows)
    assert sum(c["count"] for c in stats["classes"].values()) == len(rows)
    assert sum(c["share_of_anomalous_pixels"] for c in stats["classes"].values()) == pytest.approx(1)


def test_image_counts_with_invisible_anomalies():
    from report import image_section
    samples = [{"is_normal": True, "num_anomalies": "0", "num_visible": "0"},
               {"is_normal": False, "num_anomalies": "3", "num_visible": "0"},   # all hidden
               {"is_normal": False, "num_anomalies": "4", "num_visible": "2"}]
    section = image_section({"samples": samples})
    assert (section["normal"], section["anomalous"]) == (1, 2)
    assert section["anomalous_but_nothing_visible"] == 1
    assert section["anomalies_per_anomalous_image"] == {"3": 1, "4": 1}
