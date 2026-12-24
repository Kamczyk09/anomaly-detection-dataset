"""Scenes: drawn reproducibly, saved and read back, and rendered the same way every time."""
import copy
import json
from collections import Counter

import numpy as np
import pytest

from pipeline import NEEDS_RNG, draw_capture, load_config, render_scene, sample_scene
import scenes as scenes_module
from scenes import normal_scenes, read_scenes, sample_scenes, write_scenes


@pytest.fixture
def cfg():
    cfg = copy.deepcopy(load_config("configs/v1.toml"))
    cfg["scene"]["p_normal"] = 0.0
    cfg["scene"]["band_weights"] = {"band_0": 1.0, "band_1": 1.0}
    return cfg


@pytest.fixture(scope="module")
def captures(tmp_path_factory):
    """Two fake captures with noise, as catalogue rows."""
    rows = []
    for i in range(2):
        path = tmp_path_factory.mktemp("iq") / f"IQ_{i}.bin"
        rng = np.random.default_rng(i)
        (rng.standard_normal(2 * 1_300_000) * 500).astype(np.int32).tofile(path)
        rows.append({"source_capture": path.name, "band": f"band_{i}", "path": str(path)})
    return rows


def assert_same_sample(a, b):
    assert np.array_equal(a["image_db"], b["image_db"])
    assert np.array_equal(a["semantic_mask"], b["semantic_mask"])
    assert a["anomalies"] == b["anomalies"]


def test_sample_does_not_depend_on_how_many_are_drawn(captures, cfg):
    alone = sample_scene(17, captures, cfg, global_seed=0)
    assert sample_scenes(20, captures, cfg, 0)[17] == alone
    assert sample_scenes(200, captures, cfg, 0)[17] == alone


def test_every_sample_is_drawn_separately(captures, cfg):
    scenes = sample_scenes(20, captures, cfg, 0)
    assert len({json.dumps(scene["anomalies"]) for scene in scenes}) == 20


def test_global_seed_changes_the_samples(captures, cfg):
    assert sample_scenes(10, captures, cfg, 0) != sample_scenes(10, captures, cfg, 1)


def band_counts(cfg, n=2000):
    """How often each band is drawn when band_0 has 90 recordings and band_1 only 10."""
    captures = ([{"band": "band_0", "path": f"a{i}"} for i in range(90)]
                + [{"band": "band_1", "path": f"b{i}"} for i in range(10)])
    rng = np.random.default_rng(0)
    return Counter(draw_capture(rng, captures, cfg)["band"] for _ in range(n))


def test_equal_weights_give_equal_shares_whatever_the_band_size(cfg):
    assert band_counts(cfg)["band_0"] / 2000 == pytest.approx(0.5, abs=0.05)


def test_band_weights_set_the_shares(cfg):
    cfg["scene"]["band_weights"] = {"band_0": 1.0, "band_1": 3.0}
    assert band_counts(cfg)["band_1"] / 2000 == pytest.approx(0.75, abs=0.05)


def test_band_with_weight_zero_is_never_drawn(cfg):
    cfg["scene"]["band_weights"] = {"band_0": 0.0, "band_1": 1.0}
    assert band_counts(cfg) == {"band_1": 2000}


def test_band_in_the_config_but_not_in_the_catalogue_is_ignored(cfg):
    cfg["scene"]["band_weights"]["not_downloaded"] = 100.0
    assert set(band_counts(cfg)) == {"band_0", "band_1"}


def test_band_without_a_weight_is_an_error(cfg):
    del cfg["scene"]["band_weights"]["band_1"]
    with pytest.raises(ValueError, match="band_1"):
        band_counts(cfg)


def test_scene_survives_a_trip_through_the_file(captures, cfg, tmp_path):
    scenes = sample_scenes(50, captures, cfg, 0)
    write_scenes(scenes, tmp_path / "scenes.jsonl")
    assert read_scenes(tmp_path / "scenes.jsonl") == scenes


def test_rendering_from_the_file_gives_the_same_sample(captures, cfg, tmp_path):
    # Only classes that draw random numbers while rendering, so their stored seeds matter
    cfg["scene"]["class_weights"] = {"ofdm": 1.0, "fsk": 1.0, "tone": 1.0}
    cfg["classes"]["tone"]["thin_probability"] = 0.0
    scene = sample_scene(3, captures, cfg, 0)
    assert {a["type"] for a in scene["anomalies"]} <= NEEDS_RNG
    write_scenes([scene], tmp_path / "scenes.jsonl")
    [from_file] = read_scenes(tmp_path / "scenes.jsonl")
    assert_same_sample(render_scene(scene, cfg), render_scene(from_file, cfg))


def test_rendering_is_not_random(captures, cfg):
    scene = sample_scene(5, captures, cfg, 0)
    assert_same_sample(render_scene(scene, cfg), render_scene(scene, cfg))


def test_scene_is_plain_json(captures, cfg):
    scene = sample_scene(0, captures, cfg, 0)
    assert json.loads(json.dumps(scene)) == scene
    assert all(isinstance(a["seed"], int) for a in scene["anomalies"])


def test_rendered_sample_keeps_its_identity(captures, cfg):
    scene = sample_scene(4, captures, cfg, 0)
    sample = render_scene(scene, cfg)
    assert (sample["sample_id"], sample["source_capture"], sample["band"]) == (
        4, scene["source_capture"], scene["band"])


def test_normal_scenes_use_every_recording_once(captures, cfg):
    scenes = normal_scenes(captures)
    assert [s["source_capture"] for s in scenes] == [c["source_capture"] for c in captures]
    sample = render_scene(scenes[0], cfg)
    assert sample["is_normal"] and not sample["semantic_mask"].any()


def test_test_set_repeats_backgrounds_but_not_anomalies():
    cfg = load_config("configs/v3.toml")
    cfg["test_set"] = {"isr_levels_db": [-10, 0, 10], "images_per_band": 30}
    captures = [{"band": band, "source_capture": f"{band}_{i}", "path": ""}
                for band, n in (("27_LTE_1", 100), ("51_5G_1", 20)) for i in range(n)]
    scenes = scenes_module.test_set_scenes(captures, cfg, 0)
    levels = [scenes[k * 60:(k + 1) * 60] for k in range(3)]
    assert len(scenes) == 180
    names = [[s["source_capture"] for s in level] for level in levels]
    assert names[0] == names[1] == names[2]
    assert len(set(names[0][:30])) == 30 and len(set(names[0][30:])) == 20   # all before repeats
    for level, isr in zip(levels, (-10, 0, 10)):
        assert all(s["isr_level_db"] == isr for s in level)
        assert all(a["isr"] == isr for s in level for a in s["anomalies"])
    drawn = [json.dumps(s["anomalies"]) for s in scenes if s["anomalies"]]
    assert len(set(drawn)) == len(drawn)
