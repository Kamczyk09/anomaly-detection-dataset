"""calibrate.py: the calibration config and the visibility curve."""
import tomllib

import pytest

from calibrate import calibration_config, crossing, visibility


@pytest.mark.parametrize("mode", ["global", "local"])
def test_calibration_config(mode):
    base = open("configs/v1.toml").read()
    cfg = tomllib.loads(calibration_config(base, mode))
    original = tomllib.loads(base)
    assert cfg["power"]["isr_mode"] == mode
    assert cfg["scene"]["p_normal"] == 0.0
    assert set(cfg["scene"]["class_weights"].values()) == {1.0}
    assert set(cfg["scene"]["class_weights"]) == set(original["scene"]["class_weights"])
    assert "isr_global_db" not in cfg["classes"]["pulse"]
    assert cfg["classes"]["chirp"] == original["classes"]["chirp"]      # the rest is unchanged


def test_crossing_interpolates_between_bins():
    assert crossing([0, 10, 20], [0.0, 0.4, 0.8], 0.5) == pytest.approx(12.5)
    assert crossing([0, 10, 20], [0.6, 0.8, 1.0], 0.5) == 0
    assert crossing([0, 10, 20], [0.0, 0.1, 0.2], 0.5) is None


def test_visibility_per_class():
    rows = [{"type": "tone", "isr": -24.0, "visible": False},
            {"type": "tone", "isr": 8.0, "visible": True},
            {"type": "chirp", "isr": 8.0, "visible": False}]
    result = visibility(rows, "local")
    last = result["classes"]["all"]["visible_share"][-1]       # bin 7.5 to 10 dB
    assert last == pytest.approx(0.5)
    assert result["classes"]["tone"]["count"][0] == 1
