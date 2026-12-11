"""Random sampling and the whole path from a .bin file to an image with labels."""
import copy

import numpy as np
import pytest

from pipeline import (ANOMALY_TYPES, CLASS_IDS, anomaly_pixels, draw, draw_anomalies,
                      draw_num_anomalies, generate_spectrogram, load_config, local_isr_gain,
                      read_capture, render_anomaly)
from spectrogram import iq_to_spectrogram, power_map

FS = 61.44e6
DURATION = 1_299_200 / FS


@pytest.fixture
def cfg():
    """The real config, but with anomalies in every sample unless a test says otherwise."""
    cfg = copy.deepcopy(load_config("configs/v1.toml"))
    cfg["scene"]["p_normal"] = 0.0
    return cfg


@pytest.fixture(scope="module")
def capture(tmp_path_factory):
    """Path of a .bin file with noise, in the format of the real recordings."""
    path = tmp_path_factory.mktemp("iq") / "noise.bin"
    rng = np.random.default_rng(0)
    (rng.standard_normal(2 * 1_299_200) * 500).astype(np.int32).tofile(path)
    return path


def draw_many(kind, cfg, n=2000):
    rng = np.random.default_rng(0)
    return [ANOMALY_TYPES[kind][0](rng, cfg, DURATION) for _ in range(n)]


def frequency_limits(p):
    """Lowest and highest nominal frequency of an anomaly, from its parameters."""
    if "f_start" in p:
        return sorted([p["f_start"], p["f_stop"]])
    if "f_first" in p:
        return p["f_first"], p["f_first"] + (p["n_tones"] - 1) * p["spacing"]
    half = p.get("bandwidth", 0) / 2 + p.get("deviation", 0)
    return p["freq"] - half, p["freq"] + half


@pytest.mark.parametrize("kind", ANOMALY_TYPES)
def test_samples_stay_inside_the_recording_and_band(kind, cfg):
    for p in draw_many(kind, cfg):
        low, high = frequency_limits(p)
        assert -22e6 - 1 <= low <= high <= 22e6 + 1
        assert 0 <= p["start"] and p["stop"] <= DURATION + 1e-12
        assert p["stop"] - p["start"] >= 2e-3 - 1e-12


def test_anomalies_are_not_pushed_to_the_end(cfg):
    centres = [(p["start"] + p["stop"]) / 2 / DURATION for p in draw_many("tone", cfg, 5000)]
    assert np.mean(centres) == pytest.approx(0.5, abs=0.02)


def test_chirp_is_never_flat(cfg):
    assert all(abs(p["f_stop"] - p["f_start"]) >= 2e6 - 1 for p in draw_many("chirp", cfg))


def test_pulse_has_its_own_power_range_only_in_global_mode(cfg):
    cfg["power"]["isr_mode"] = "global"
    values = [p["isr"] for p in draw_many("pulse", cfg)]
    assert min(values) >= 0 and max(values) > 14
    cfg["power"]["isr_mode"] = "local"
    values = [p["isr"] for p in draw_many("pulse", cfg)]
    assert min(values) < -9 and max(values) <= 10


def test_chirp_train_ramp_fits_in_the_shortest_chirp(cfg):
    for p in draw_many("chirp_train", cfg):
        chirp = p["duty_cycle"] * (p["stop"] - p["start"]) / p["n_chirps"]
        assert p["ramp"] <= chirp / 2


@pytest.mark.parametrize("dist, share", [("uniform", 0.263), ("loguniform", 0.5)])
def test_draw_distributions(dist, share):
    rng = np.random.default_rng(0)
    spec = {"dist": dist, "min": 120e3, "max": 500e3}
    values = np.array([draw(rng, spec) for _ in range(20000)])
    middle = np.sqrt(120e3 * 500e3)                # middle of the range on a log scale
    expected = (middle - 120e3) / 380e3 if dist == "uniform" else share
    assert np.mean(values < middle) == pytest.approx(expected, abs=0.02)


def test_every_class_has_its_own_id():
    assert set(CLASS_IDS) == set(ANOMALY_TYPES)
    assert len(set(CLASS_IDS.values())) == len(CLASS_IDS) and 0 not in CLASS_IDS.values()


def test_same_seed_gives_same_sample(capture, cfg):
    a, b = [generate_spectrogram(capture, cfg, np.random.default_rng(5)) for _ in range(2)]
    assert np.array_equal(a["image_db"], b["image_db"])
    assert np.array_equal(a["semantic_mask"], b["semantic_mask"])
    assert a["anomalies"] == b["anomalies"]


def test_normal_sample_is_the_clean_image(capture, cfg):
    cfg["scene"]["p_normal"] = 1.0
    sample = generate_spectrogram(capture, cfg, np.random.default_rng(0))
    clean, _ = iq_to_spectrogram(read_capture(capture, 1_299_200), FS)
    assert np.array_equal(sample["image_db"], clean)
    assert not sample["semantic_mask"].any() and sample["anomalies"] == []
    assert sample["is_normal"]


def test_invisible_anomaly_does_not_make_a_sample_normal(capture, cfg):
    cfg["power"]["isr_db"] = -200.0
    cfg["scene"]["class_weights"] = {"tone": 1.0}
    sample = generate_spectrogram(capture, cfg, np.random.default_rng(0))
    assert not sample["is_normal"] and not sample["semantic_mask"].any()
    assert not any(a["visible"] for a in sample["anomalies"])


@pytest.mark.parametrize("p_normal", [0.0, 0.3, 1.0])
def test_share_of_normal_samples(cfg, p_normal):
    cfg["scene"]["p_normal"] = p_normal
    rng = np.random.default_rng(0)
    counts = np.array([draw_num_anomalies(rng, cfg) for _ in range(5000)])
    assert np.mean(counts == 0) == pytest.approx(p_normal, abs=0.02)
    assert set(counts[counts > 0]) <= {3, 4, 5}


@pytest.mark.parametrize("kind", ANOMALY_TYPES)
def test_local_isr_hits_its_target(kind, capture, cfg):
    cfg["power"]["isr_mode"] = "local"
    cfg["scene"]["num_anomalies"] = 1
    cfg["scene"]["class_weights"] = {kind: 1.0}
    iq = read_capture(capture, 1_299_200)
    p_background, _ = power_map(iq, FS)
    [anomaly] = draw_anomalies(np.random.default_rng(3), cfg)
    alone = render_anomaly(iq, FS, anomaly)
    gain = local_isr_gain(power_map(alone, FS)[0], p_background, anomaly["isr"],
                          cfg["power"]["local_fraction"])
    # Measured again from the rescaled signal itself
    p, _ = power_map(alone * gain, FS)
    mask = anomaly_pixels(p, cfg["power"]["local_fraction"])
    measured = 10 * np.log10(p[mask].sum() / p_background[mask].sum())
    assert measured == pytest.approx(anomaly["isr"], abs=0.01)


def test_wrong_isr_mode_is_refused(capture, cfg):
    cfg["power"]["isr_mode"] = "lokal"
    with pytest.raises(ValueError):
        generate_spectrogram(capture, cfg, np.random.default_rng(0))


def test_short_capture_is_refused(tmp_path):
    path = tmp_path / "short.bin"
    np.zeros(100, dtype=np.int32).tofile(path)
    with pytest.raises(ValueError):
        read_capture(path, 1_299_200)
