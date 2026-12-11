"""Physics of each anomaly class: does it appear where, and as strongly as, it should?"""
import numpy as np
import pytest

from anomalies import (add_tone, add_chirp, add_chirp_train, add_pulse, add_comb, add_ofdm,
                       add_fsk)
from labels import bounding_box
from spectrogram import power_map

FS = 61.44e6
N = 1_299_200
START, STOP = 4e-3, 16e-3


def column(freq_hz):
    """Image column of a frequency: 120 kHz per column, column 0 starts at -24 MHz."""
    return int((freq_hz + 24e6) / 120e3)


def row(time_s):
    """Image row of a time: about 52.7 us per row."""
    return int(time_s / 52.67e-6)


def count_runs(flags):
    """Number of separate groups of neighbouring True values."""
    padded = np.concatenate([[False], flags])
    return int(np.sum(padded[1:] & ~padded[:-1]))


def strong(p):
    """Pixels within 20 dB of the strongest pixel."""
    return p > p.max() / 100


@pytest.fixture(scope="module")
def background():
    """Complex noise with average power 1."""
    rng = np.random.default_rng(0)
    return (rng.standard_normal(N) + 1j * rng.standard_normal(N)) / np.sqrt(2)


def test_tone_is_in_the_right_place(background):
    p, _ = power_map(add_tone(background, FS, 15.06e6, START, STOP, 0) - background, FS)
    box = bounding_box(strong(p))
    assert abs(p.sum(axis=0).argmax() - column(15.06e6)) <= 1
    assert abs(box["y0"] - row(START)) <= 4 and abs(box["y1"] - row(STOP)) <= 4


def test_tone_at_zero_hz_is_kept():
    p, _ = power_map(np.ones(N, dtype=complex), FS)
    assert p.sum(axis=0).argmax() == 200


@pytest.mark.parametrize("bandwidth_hz", [240e3, 480e3])
def test_thick_tone_has_the_requested_width(background, bandwidth_hz):
    thick = add_tone(background, FS, 15e6, START, STOP, 0, bandwidth_hz=bandwidth_hz,
                     rng=np.random.default_rng(1)) - background
    spectrum = np.abs(np.fft.fft(thick)) ** 2
    f = np.fft.fftfreq(N, 1 / FS)
    inside = np.abs(f - 15e6) < bandwidth_hz / 2
    # A raised cosine with roll-off 0.5 holds about 91% of its power between its -3 dB points
    assert 0.87 < spectrum[inside].sum() / spectrum.sum() < 0.95


@pytest.mark.parametrize("f_start, f_stop", [(-10e6, 10e6), (10e6, -10e6)])
def test_chirp_moves_from_start_to_stop(background, f_start, f_stop):
    p, _ = power_map(add_chirp(background, FS, f_start, f_stop, START, STOP, 0) - background, FS)
    for time_s, freq in [(6e-3, f_start + (f_stop - f_start) / 6), (10e-3, 0)]:
        assert abs(p[row(time_s)].argmax() - column(freq)) <= 3


@pytest.mark.parametrize("n_chirps", [2, 5])
def test_chirp_train_has_separate_chirps(background, n_chirps):
    train = add_chirp_train(background, FS, 2e6, 10e6, n_chirps, 0.7, START, STOP, 0)
    p, _ = power_map(train - background, FS)
    assert count_runs(strong(p).any(axis=1)) == n_chirps


def test_pulse_count(background):
    p, _ = power_map(add_pulse(background, FS, 5e6, START, STOP, 0, period=2e-3) - background, FS)
    assert count_runs(strong(p).any(axis=1)) == 6


def test_comb_has_all_teeth(background):
    p, _ = power_map(add_comb(background, FS, 2.06e6, 2.4e6, 5, START, STOP, 0) - background, FS)
    assert count_runs(strong(p).any(axis=0)) == 5


def test_ofdm_fills_its_bandwidth(background):
    ofdm = add_ofdm(background, FS, 5e6, 6e6, START, STOP, 0, np.random.default_rng(1))
    p, _ = power_map(ofdm - background, FS)
    profile = p.sum(axis=0)
    cols = np.flatnonzero(profile > np.median(profile[column(3e6):column(7e6)]) / 2)
    assert abs(cols[0] - column(2e6)) <= 2 and abs(cols[-1] - column(8e6)) <= 2


def test_fsk_uses_two_frequencies(background):
    fsk = add_fsk(background, FS, 5.06e6, 1.5e6, 0.5e-3, START, STOP, 0, np.random.default_rng(1))
    p, _ = power_map(fsk - background, FS)
    used = strong(p).any(axis=0)
    assert count_runs(used) == 2
    assert used[column(3.56e6)] and used[column(6.56e6)]


@pytest.mark.parametrize("isr", [-10, 5])
def test_global_isr_is_the_power_while_on(background, isr):
    rng = np.random.default_rng(1)
    # OFDM is wide enough for a steady average; the others follow the same amplitude rule
    signals = [add_tone(background, FS, 5e6, START, STOP, isr),
               add_chirp(background, FS, -5e6, 5e6, START, STOP, isr),
               add_comb(background, FS, 2e6, 1e6, 4, START, STOP, isr),
               add_ofdm(background, FS, 5e6, 6e6, START, STOP, isr, rng)]
    on = slice(int(6e-3 * FS), int(14e-3 * FS))
    reference = np.mean(np.abs(background) ** 2)
    for x in signals:
        power = np.mean(np.abs((x - background)[on]) ** 2)
        assert 10 * np.log10(power / reference) == pytest.approx(isr, abs=0.2)


def test_thick_line_without_rng_is_refused(background):
    with pytest.raises(ValueError):
        add_tone(background, FS, 5e6, START, STOP, 0, bandwidth_hz=2e5)
