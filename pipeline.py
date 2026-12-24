"""Random anomaly pipeline, driven by a TOML config, in two separate stages:

1. sample_scene: draw everything random about one sample (background, anomalies, all their
   parameters) into a scene, a plain dict that can be saved as one line of scenes.jsonl.
2. render_scene: turn a scene into a spectrogram and its labels. Nothing random happens here,
   so the same scene always gives the same result.

Usage:
    cfg = load_config("configs/v3.toml")
    captures = catalogue.load_catalogue("data/catalogue.csv")
    scene = sample_scene(sample_id=17, captures=captures, cfg=cfg, global_seed=0)
    sample = render_scene(scene, cfg)
    sample = generate_spectrogram("data/iq/IQ_....bin", cfg, rng)  # shortcut: a chosen background
"""
import tomllib

import numpy as np

from anomalies import (add_tone, add_chirp, add_chirp_train, add_pulse, add_comb, add_ofdm,
                       add_fsk)
from labels import anomaly_labels, instance_map, semantic_mask
from spectrogram import iq_to_spectrogram, power_map


def load_config(path):
    """Read a TOML config file into a dict."""
    with open(path, "rb") as f:
        return tomllib.load(f)


def read_capture(path, num_samples):
    """Complex I/Q from a .bin file (interleaved int32: I, Q, I, Q, ...), first num_samples."""
    raw = np.fromfile(path, dtype=np.int32, count=2 * num_samples)
    if len(raw) < 2 * num_samples:
        raise ValueError(f"{path} has fewer than {num_samples} samples")
    return raw[0::2] + 1j * raw[1::2]


def draw(rng, spec):
    """One value from a config entry: a plain number, or {dist = "uniform" / "loguniform" /
    "triangular" / "choice"}."""
    if not isinstance(spec, dict):
        return spec
    if spec["dist"] == "uniform":
        return rng.uniform(spec["min"], spec["max"])
    if spec["dist"] == "loguniform":
        # Uniform in log scale: for ranges spanning several factors, small values are as
        # likely as large ones (plain uniform would put most draws near the maximum)
        return float(np.exp(rng.uniform(np.log(spec["min"]), np.log(spec["max"]))))
    if spec["dist"] == "triangular":
        # Most likely at min, falling linearly to zero at max: the distance between two random
        # points on a line is distributed like this
        return rng.triangular(spec["min"], spec["min"], spec["max"])
    if spec["dist"] == "choice":
        weights = spec.get("weights", [1] * len(spec["values"]))
        p = np.array(weights) / np.sum(weights)
        return rng.choice(spec["values"], p=p).item()
    raise ValueError(f"unknown distribution: {spec['dist']}")


def _window(rng, cfg, kind, duration):
    """Start and stop [s] of one anomaly, inside the recording.

    A class with its own duration_s may also have overrun_s: its anomalies may begin up to that
    long before the recording or end that long after it, and are cut at the edge.
    """
    c, shortest = cfg["classes"][kind], cfg["scene"]["min_duration_s"]
    # Length first, then position: drawing start first would push anomalies towards the end
    if "duration_s" not in c:
        length = rng.uniform(shortest, duration)
        start = rng.uniform(0, duration - length)
        return start, start + length
    while True:                                 # again if too little is left after cutting
        length = draw(rng, c["duration_s"])
        limits = (-c["overrun_s"], duration - length + c["overrun_s"])
        start = rng.uniform(min(limits), max(limits))
        stop = min(start + length, duration)
        start = max(start, 0.0)
        if stop - start >= shortest:
            return start, stop


def _window_and_power(rng, cfg, kind, duration):
    """Start, stop [s] and isr [dB] of one anomaly; every class draws them the same way."""
    start, stop = _window(rng, cfg, kind, duration)
    return {"start": start, "stop": stop, "isr": draw(rng, _isr_spec(cfg, kind))}


def _f_max(cfg, kind):
    """Anomalies of this class stay inside +/- this frequency [Hz]; a class may have its own."""
    return cfg["classes"][kind].get("f_max_hz", cfg["scene"]["f_max_hz"])


def _isr_spec(cfg, kind):
    """Config entry with the isr range of this class.

    A class may have its own range for the global mode only: the local mode already measures
    power where the anomaly is, so there one range is fair to every class.
    """
    if cfg["power"]["isr_mode"] == "global":
        return cfg["classes"][kind].get("isr_global_db", cfg["power"]["isr_db"])
    return cfg["power"]["isr_db"]


def _sweep(rng, c, f_max):
    """Start and stop frequency [Hz] of a chirp that stays inside +/-f_max."""
    sweep = draw(rng, c["sweep_hz"])
    f_low = rng.uniform(-f_max, f_max - sweep)
    if draw(rng, c["direction"]) > 0:                   # +1 rising, -1 falling
        return f_low, f_low + sweep
    return f_low + sweep, f_low


# One function per anomaly class: draws its parameters (as the add_* function expects them).

def _bandwidth(rng, c):
    """Line thickness [Hz]: 0 (a thin line) with probability thin_probability, else drawn."""
    if rng.uniform() < c["thin_probability"]:
        return 0.0
    return draw(rng, c["bandwidth_hz"])


def sample_tone(rng, cfg, duration):
    c, f_max = cfg["classes"]["tone"], _f_max(cfg, "tone")
    return {"freq": rng.uniform(-f_max, f_max), "ramp": c["ramp_s"],
            "bandwidth_hz": _bandwidth(rng, c), **_window_and_power(rng, cfg, "tone", duration)}


def sample_chirp(rng, cfg, duration):
    c, f_max = cfg["classes"]["chirp"], _f_max(cfg, "chirp")
    f_start, f_stop = _sweep(rng, c, f_max)
    return {"f_start": f_start, "f_stop": f_stop,
            "ramp": c["ramp_s"], "bandwidth_hz": _bandwidth(rng, c),
            **_window_and_power(rng, cfg, "chirp", duration)}


def sample_chirp_train(rng, cfg, duration):
    c, f_max = cfg["classes"]["chirp_train"], _f_max(cfg, "chirp_train")
    f_start, f_stop = _sweep(rng, c, f_max)
    return {"f_start": f_start, "f_stop": f_stop, "n_chirps": draw(rng, c["n_chirps"]),
            "duty_cycle": draw(rng, c["duty_cycle"]), "ramp": c["ramp_s"],
            **_window_and_power(rng, cfg, "chirp_train", duration)}


def sample_pulse(rng, cfg, duration):
    c, f_max = cfg["classes"]["pulse"], _f_max(cfg, "pulse")
    params = {"freq": rng.uniform(-f_max, f_max),
              "period": draw(rng, c["period_s"]), "width": draw(rng, c["width_s"]),
              **_window_and_power(rng, cfg, "pulse", duration)}
    if "isr_reference_width_s" in c and cfg["power"]["isr_mode"] == "global":
        # isr is a peak power, so a shorter pulse would look fainter. Here the drawn isr holds for
        # a pulse of the reference width, and others get the peak power that looks as bright
        params["isr"] += 20 * float(np.log10(c["isr_reference_width_s"] / params["width"]))
    return params


def sample_comb(rng, cfg, duration):
    c, f_max = cfg["classes"]["comb"], _f_max(cfg, "comb")
    n_tones = draw(rng, c["n_tones"])
    spacing = draw(rng, c["spacing_hz"])
    f_first = rng.uniform(-f_max, f_max - (n_tones - 1) * spacing)  # last tone stays in band
    return {"f_first": f_first, "spacing": spacing, "n_tones": n_tones, "ramp": c["ramp_s"],
            **_window_and_power(rng, cfg, "comb", duration)}


def sample_ofdm(rng, cfg, duration):
    c, f_max = cfg["classes"]["ofdm"], _f_max(cfg, "ofdm")
    bandwidth = draw(rng, c["bandwidth_hz"])
    freq = rng.uniform(-f_max + bandwidth / 2, f_max - bandwidth / 2)  # whole block in band
    return {"freq": freq, "bandwidth": bandwidth,
            "subcarrier_spacing": c["subcarrier_spacing_hz"], "ramp": c["ramp_s"],
            **_window_and_power(rng, cfg, "ofdm", duration)}


def sample_fsk(rng, cfg, duration):
    c, f_max = cfg["classes"]["fsk"], _f_max(cfg, "fsk")
    deviation = draw(rng, c["deviation_hz"])
    freq = rng.uniform(-f_max + deviation, f_max - deviation)  # both frequencies in band
    return {"freq": freq, "deviation": deviation,
            "symbol_duration": draw(rng, c["symbol_duration_s"]), "ramp": c["ramp_s"],
            **_window_and_power(rng, cfg, "fsk", duration)}


# Anomaly class -> (function drawing its parameters, function adding it to the signal)
ANOMALY_TYPES = {
    "tone": (sample_tone, add_tone),
    "chirp": (sample_chirp, add_chirp),
    "chirp_train": (sample_chirp_train, add_chirp_train),
    "pulse": (sample_pulse, add_pulse),
    "comb": (sample_comb, add_comb),
    "ofdm": (sample_ofdm, add_ofdm),
    "fsk": (sample_fsk, add_fsk),
}

# These classes draw random numbers while rendering (OFDM/FSK symbols, the noise that makes a
# tone or chirp thick). Their scene entry holds a seed for that, so rendering stays repeatable
NEEDS_RNG = {"tone", "chirp", "ofdm", "fsk"}

# Fixed class ids used in the masks; 0 is the background. Never renumber existing classes.
CLASS_IDS = {"tone": 1, "chirp": 2, "pulse": 3, "comb": 4, "ofdm": 5, "fsk": 6, "chirp_train": 7}


def anomaly_pixels(p_anomaly, fraction):
    """Mask of the strongest spectrogram pixels that together hold `fraction` of the energy."""
    values = np.sort(p_anomaly.ravel())[::-1]
    n_pixels = np.searchsorted(np.cumsum(values), fraction * values.sum()) + 1
    return p_anomaly >= values[n_pixels - 1]


def local_isr_gain(p_anomaly, p_background, isr, fraction):
    """Amplitude factor that makes the anomaly's local ISR (on the spectrogram) equal isr [dB].

    Local ISR = sum of anomaly power / sum of background power, both over the anomaly's pixels.
    Measuring there, and not over the whole recording, makes isr mean the same contrast
    whether the anomaly is narrow or wide, on top of the LTE channel or in an empty band.
    """
    mask = anomaly_pixels(p_anomaly, fraction)
    measured = np.sum(p_anomaly[mask]) / np.sum(p_background[mask])
    # Power grows with amplitude squared, so one rescaling hits the target exactly
    return np.sqrt(10 ** (isr / 10) / measured)


def draw_num_anomalies(rng, cfg):
    """Number of anomalies in one sample: 0 (a normal sample) with probability p_normal."""
    if rng.uniform() < cfg["scene"]["p_normal"]:
        return 0
    return draw(rng, cfg["scene"]["num_anomalies"])


def draw_anomalies(rng, cfg):
    """Classes and parameters of all anomalies of one sample, as a list of dicts.

    Every dict holds the type, all parameters of its add_* function and a seed for the random
    numbers the anomaly needs while rendering.
    """
    duration = cfg["capture"]["num_samples"] / cfg["capture"]["sample_rate_hz"]
    weights = cfg["scene"]["class_weights"]
    classes = list(weights)
    p = np.array([weights[k] for k in classes]) / sum(weights.values())

    anomalies = []
    for _ in range(draw_num_anomalies(rng, cfg)):
        kind = str(rng.choice(classes, p=p))
        params = ANOMALY_TYPES[kind][0](rng, cfg, duration)
        anomalies.append({"type": kind, **params, "seed": int(rng.integers(2 ** 32))})
    return anomalies


def draw_capture(rng, captures, cfg):
    """One background recording: first the band (by band_weights), then a recording of that band."""
    weights = cfg["scene"]["band_weights"]
    present = {capture["band"] for capture in captures}
    missing = present - set(weights)
    if missing:
        raise ValueError(f"bands without a weight in scene.band_weights: {sorted(missing)}")

    bands = [band for band in weights if band in present]
    p = np.array([weights[band] for band in bands])
    if p.sum() <= 0:
        raise ValueError("every band in the catalogue has weight 0 in scene.band_weights")
    band = rng.choice(bands, p=p / p.sum())
    in_band = [capture for capture in captures if capture["band"] == band]
    return in_band[rng.integers(len(in_band))]


def sample_scene(sample_id, captures, cfg, global_seed):
    """Everything random about one sample, as a dict that can be saved as JSON.

    The random generator depends only on (global_seed, sample_id), so sample 17 is the same
    whether 100 or 10,000 samples are drawn, and in whatever order.
    captures: usable rows of the catalogue (catalogue.load_catalogue).
    """
    rng = np.random.default_rng([global_seed, sample_id])
    capture = draw_capture(rng, captures, cfg)
    return make_scene(sample_id, global_seed, capture, draw_anomalies(rng, cfg))


def make_scene(sample_id, global_seed, capture, anomalies):
    """A scene from a row of the catalogue and a list of anomalies (empty: a normal image)."""
    return {"sample_id": sample_id,
            "global_seed": global_seed,
            "source_capture": capture["source_capture"],
            "band": capture["band"],
            "path": capture["path"],
            # Calibration of the receiver; recordings without metadata have none
            "level_offset_db": float(capture.get("level_offset_db") or 0.0),
            "anomalies": anomalies}


def render_anomaly(iq, fs, anomaly):
    """The anomaly alone (without the background), from its scene entry."""
    kind = anomaly["type"]
    params = {k: v for k, v in anomaly.items() if k not in ("type", "seed")}
    if kind in NEEDS_RNG:
        params["rng"] = np.random.default_rng(anomaly["seed"])
    # Each anomaly is made against the clean recording, so `isr` always refers to the
    # recording itself and not to the anomalies added before it
    return ANOMALY_TYPES[kind][1](iq, fs, **params) - iq


def band_to_global_isr(anomaly, band, iq, cfg):
    """ISR [dB] relative to this recording of an anomaly whose isr is relative to its band.

    In band mode 0 dB is a fixed power per band ([power.band_level_db], in dB of the IQ samples),
    the same for quiet and busy recordings of that band.
    """
    levels = cfg["power"]["band_level_db"]
    if band not in levels:
        raise ValueError(f'isr_mode "band": no level for band {band} in power.band_level_db')
    isr = anomaly["isr"] + levels[band] - 10 * np.log10(np.mean(np.abs(iq) ** 2))
    isr += cfg["classes"][anomaly["type"]].get("band_offset_db", 0.0)
    if anomaly["type"] == "pulse":
        # add_pulse takes the peak power. A pulse is much shorter than one spectrum window, so to
        # look as bright as a tone it needs a higher peak, and the shorter it is, the higher
        reference_s = cfg["classes"]["pulse"]["isr_reference_width_s"]
        isr += 20 * np.log10(reference_s / anomaly["width"])
    return float(isr)


def render_scene(scene, cfg):
    """Spectrogram and labels of one scene. Nothing random happens here.

    Returns a dict:
        is_normal      True if no anomaly was inserted. An anomaly that was inserted but is not
                       visible still makes the sample not normal
        image_db       float (400, 400) spectrogram in dB, rows = time, columns = frequency
        semantic_mask  uint8 (400, 400) class id per pixel, 0 = background
        instance_mask  uint8 (400, 400) number of the anomaly per pixel: 1 = anomalies[0],
                       2 = anomalies[1], ..., 0 = background
        anomalies      the scene's anomaly dicts plus class_id, visible, mask_pixels and, if
                       visible, the box in pixels (x0, y0, x1, y1) and in Hz / s
        duration_ms    time covered by the image
    and the scene's sample_id, source_capture, band and isr_level_db, if it has them.
    """
    isr_mode = cfg["power"]["isr_mode"]
    if isr_mode not in ("global", "local", "band"):
        raise ValueError(f'isr_mode must be "global", "local" or "band", not "{isr_mode}"')
    fs = cfg["capture"]["sample_rate_hz"]
    threshold_db = cfg["labels"]["mask_threshold_db"]
    iq = read_capture(scene["path"], cfg["capture"]["num_samples"])
    p_background, _ = power_map(iq, fs)

    mixed = iq.copy()
    anomalies = []
    p_anomalies = []
    for anomaly in scene["anomalies"]:
        to_render = anomaly
        if isr_mode == "band":
            to_render = {**anomaly, "isr": band_to_global_isr(anomaly, scene.get("band"), iq, cfg)}
        anomaly_alone = render_anomaly(iq, fs, to_render)
        p_anomaly, _ = power_map(anomaly_alone, fs)
        if isr_mode == "local":
            gain = local_isr_gain(p_anomaly, p_background, anomaly["isr"],
                                  cfg["power"]["local_fraction"])
            anomaly_alone = anomaly_alone * gain
            p_anomaly = p_anomaly * gain ** 2
        mixed += anomaly_alone
        labels = anomaly_labels(p_anomaly, p_background, threshold_db, fs)
        anomalies.append({**anomaly, "class_id": CLASS_IDS[anomaly["type"]], **labels})
        p_anomalies.append(p_anomaly)

    class_ids = [a["class_id"] for a in anomalies]
    image_db, duration_ms = iq_to_spectrogram(mixed, fs, scene.get("level_offset_db", 0.0))
    sample = {key: scene[key] for key in ("sample_id", "source_capture", "band", "isr_level_db")
              if key in scene}
    sample.update({"is_normal": len(anomalies) == 0,
                   "image_db": image_db,
                   "semantic_mask": semantic_mask(p_anomalies, class_ids, p_background,
                                                  threshold_db),
                   "instance_mask": instance_map(p_anomalies, p_background, threshold_db),
                   "anomalies": anomalies,
                   "duration_ms": duration_ms})
    return sample


def generate_spectrogram(path, cfg, rng):
    """Shortcut for trying things out: random anomalies on the capture at `path`, rendered."""
    return render_scene({"path": path, "anomalies": draw_anomalies(rng, cfg)}, cfg)
