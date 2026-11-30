import numpy as np


def _amplitude(iq, isr):
    """Amplitude giving power = average power of iq * 10^(isr/10)."""
    power = np.mean(np.abs(iq) ** 2) # average power of the iq signal
    return np.sqrt(power * 10 ** (isr / 10)) # amplitude of the anomaly with given isr 


def _envelope(t, start, stop, ramp):
    """1 inside [start, stop], 0 outside, with rounded (raised-cosine) edges."""
    env = np.clip(np.minimum(t - start, stop - t) / ramp, 0, 1)
    return np.sin(np.pi / 2 * env) ** 2


def _band_noise(n, fs, bandwidth_hz, rng):
    """Complex noise of unit power, bandwidth_hz wide around 0 Hz, shape (n,).

    Multiplying a carrier by it widens its line on the spectrogram, like a modulated transmitter.
    The power spectrum is a raised cosine (roll-off 0.5), the usual shape behind a real transmit
    filter: flat up to +/-bandwidth_hz/4, half power (-3 dB) at +/-bandwidth_hz/2 and exactly
    zero beyond +/-0.75 * bandwidth_hz. A sharp cut-off would look artificial, and a spectrum
    without a hard edge would look wider the stronger the anomaly is.
    bandwidth_hz = 0 returns ones, so the carrier stays a thin line.
    """
    if bandwidth_hz == 0:
        return np.ones(n)
    if rng is None:
        raise ValueError("bandwidth_hz > 0 needs rng=np.random.default_rng(seed)")
    noise = rng.standard_normal(n) + 1j * rng.standard_normal(n)
    f = np.abs(np.fft.fftfreq(n, d=1 / fs))
    edge = np.clip((f - bandwidth_hz / 4) / (bandwidth_hz / 2), 0, 1)  # 0 flat part, 1 zero
    # cos on the amplitude gives cos^2, i.e. a raised cosine, on the power
    shaped = np.fft.ifft(np.fft.fft(noise) * np.cos(np.pi / 2 * edge))
    return shaped / np.sqrt(np.mean(np.abs(shaped) ** 2))  # unit power, so isr keeps its meaning


def add_tone(iq, fs, freq, start, stop, isr, ramp=0.2e-3, bandwidth_hz=0.0, rng=None):
    """Tone at frequency freq [Hz], bandwidth_hz wide. Spectrogram: vertical line."""
    t = np.arange(len(iq)) / fs
    tone = np.exp(2j * np.pi * freq * t) * _band_noise(len(iq), fs, bandwidth_hz, rng)
    return iq + _amplitude(iq, isr) * tone * _envelope(t, start, stop, ramp)


def add_chirp(iq, fs, f_start, f_stop, start, stop, isr, ramp=0.2e-3, bandwidth_hz=0.0, rng=None):
    """Linear sweep from f_start to f_stop [Hz], bandwidth_hz wide. Spectrogram: slanted line."""
    t = np.arange(len(iq)) / fs
    tau = t - start                                   # time since the chirp began
    k = (f_stop - f_start) / (stop - start)           # sweep rate [Hz/s]
    chirp = np.exp(2j * np.pi * (f_start * tau + 0.5 * k * tau ** 2))
    chirp = chirp * _band_noise(len(iq), fs, bandwidth_hz, rng)
    return iq + _amplitude(iq, isr) * chirp * _envelope(t, start, stop, ramp)


def add_chirp_train(iq, fs, f_start, f_stop, n_chirps, duty_cycle, start, stop, isr,
                    ramp=0.05e-3):
    """n_chirps short chirps one after another, each sweeping from f_start to f_stop [Hz].

    The window [start, stop] is split into n_chirps equal periods; each chirp fills duty_cycle
    of its period (0..1), so chirps never overlap and there is always a gap between them.
    Every chirp has its own smooth on/off; `ramp` should be at most half a chirp's duration.
    Spectrogram: parallel slanted lines.
    """
    t = np.arange(len(iq)) / fs
    period = (stop - start) / n_chirps
    chirp_duration = duty_cycle * period
    k = (f_stop - f_start) / chirp_duration            # sweep rate [Hz/s]
    train = np.zeros(len(t), dtype=complex)
    for i in range(n_chirps):
        chirp_start = start + i * period
        tau = t - chirp_start                           # time since this chirp began
        chirp = np.exp(2j * np.pi * (f_start * tau + 0.5 * k * tau ** 2))
        train += chirp * _envelope(t, chirp_start, chirp_start + chirp_duration, ramp)
    return iq + _amplitude(iq, isr) * train


def add_pulse(iq, fs, freq, start, stop, isr, period=2e-3, width=0.2e-6):
    """Train of short Gaussian pulses at freq [Hz], one every `period` [s].

    Spectrogram: short horizontal dashes. A shorter `width` [s] gives wider dashes.
    `isr` sets the peak power of a pulse.
    """
    t = np.arange(len(iq)) / fs
    train = np.zeros(len(t))
    for center in np.arange(start, stop, period):
        train += np.exp(-0.5 * ((t - center) / width) ** 2)
    carrier = np.exp(2j * np.pi * freq * t)
    return iq + _amplitude(iq, isr) * train * carrier


def add_comb(iq, fs, f_first, spacing, n_tones, start, stop, isr, ramp=0.2e-3):
    """n_tones equally spaced tones: f_first, f_first + spacing, ... [Hz].

    Spectrogram: several parallel vertical lines. `isr` sets the power of all tones together.
    """
    t = np.arange(len(iq)) / fs
    comb = np.zeros(len(t), dtype=complex)
    for k in range(n_tones): #adding multiple tones, evenly spaced out 
        comb += np.exp(2j * np.pi * (f_first + k * spacing) * t)
    comb /= np.sqrt(n_tones)                          # unit power, whatever the number of tones
    return iq + _amplitude(iq, isr) * comb * _envelope(t, start, stop, ramp)


def add_ofdm(iq, fs, freq, bandwidth, start, stop, isr, rng, subcarrier_spacing=15e3,
             ramp=0.2e-3):
    """OFDM carrier: many subcarriers with random QPSK symbols, centred at freq [Hz].

    Spectrogram: a filled rectangle `bandwidth` [Hz] wide.
    rng: np.random.Generator for the random symbols.
    """
    t = np.arange(len(iq)) / fs
    symbol_len = int(round(fs / subcarrier_spacing))  # samples per OFDM symbol (4096 at 61.44 MHz)
    n_symbols = len(iq) // symbol_len + 1

    # Random QPSK symbol on each subcarrier inside the bandwidth, zero elsewhere
    bins = np.fft.fftfreq(symbol_len, d=1 / fs)
    used = np.abs(bins) <= bandwidth / 2
    qpsk = (rng.choice([-1, 1], size=(n_symbols, used.sum()))
            + 1j * rng.choice([-1, 1], size=(n_symbols, used.sum())))
    grid = np.zeros((n_symbols, symbol_len), dtype=complex)
    grid[:, used] = qpsk

    # One inverse FFT per symbol turns the subcarriers into a time signal
    ofdm = np.fft.ifft(grid, axis=1).ravel()[:len(iq)]
    ofdm /= np.sqrt(np.mean(np.abs(ofdm) ** 2))       # unit power
    carrier = np.exp(2j * np.pi * freq * t)
    return iq + _amplitude(iq, isr) * ofdm * carrier * _envelope(t, start, stop, ramp)


def add_fsk(iq, fs, freq, deviation, symbol_duration, start, stop, isr, rng, ramp=0.1e-3):
    """2-FSK: a tone jumping at random between freq - deviation and freq + deviation [Hz].

    Each symbol lasts `symbol_duration` [s]. Neighbouring symbols with the same bit form one
    burst, and every burst gets its own smooth on/off, so the jumps do not smear over all
    frequencies and the tone never fades between equal symbols. `ramp` should be at most
    symbol_duration / 2. Spectrogram: dashes alternating between two frequencies.
    rng: np.random.Generator for the random bits.
    """
    t = np.arange(len(iq)) / fs
    symbol_starts = np.arange(start, stop, symbol_duration)
    bits = rng.choice([-1, 1], size=len(symbol_starts))

    # Indices of the first symbol of each burst: wherever the bit changes
    burst_starts = [0] + [k for k in range(1, len(bits)) if bits[k] != bits[k - 1]]
    burst_ends = burst_starts[1:] + [len(bits)]

    fsk = np.zeros(len(t), dtype=complex)
    for k0, k1 in zip(burst_starts, burst_ends):
        s0 = symbol_starts[k0]
        s1 = min(start + k1 * symbol_duration, stop)
        tone = np.exp(2j * np.pi * (freq + deviation * bits[k0]) * t)
        fsk += tone * _envelope(t, s0, s1, ramp)
    return iq + _amplitude(iq, isr) * fsk
