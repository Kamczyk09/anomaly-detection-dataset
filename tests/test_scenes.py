"""Scenes: drawn reproducibly, saved and read back, and rendered the same way every time."""
import copy
import json

import numpy as np
import pytest

from pipeline import NEEDS_RNG, load_config, render_scene, sample_scene
from scenes import read_scenes, sample_scenes, write_scenes


@pytest.fixture
def cfg():
    cfg = copy.deepcopy(load_config("configs/v1.toml"))
    cfg["scene"]["p_normal"] = 0.0
    return cfg


@pytest.fixture(scope="module")
def captures(tmp_path_factory):
    """Two fake captures with noise, as catalogue rows."""
    rows = []
    for i in range(2):
        path = tmp_path_factory.mktemp("iq") / f"IQ_{i}.bin"
        rng = np.random.default_rng(i)
        (rng.standard_normal(2 * 1_299_200) * 500).astype(np.int32).tofile(path)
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
