"""Figures of the dataset report (report.py). The only module of the generator using matplotlib."""
import matplotlib

matplotlib.use("Agg")       # files only, no window
import matplotlib.pyplot as plt
import numpy as np

from spectrogram import stored_to_db

EXTENT = [-24, 24, 21.1, 0]     # frequency [MHz] left to right, time [ms] top to bottom


def save(fig, out, name, dpi=80):
    fig.tight_layout()
    fig.savefig(out / name, dpi=dpi)
    plt.close(fig)
    return name


def show_image(ax, image, title):
    image = stored_to_db(image)
    ax.imshow(image, cmap="magma", aspect="auto", extent=EXTENT,
              vmin=np.percentile(image, 1), vmax=np.percentile(image, 99.9))
    ax.set_title(title, fontsize=8)


def show_mask(ax, mask):
    ax.set_facecolor("black")
    ax.imshow(np.ma.masked_equal(np.asarray(mask), 0), cmap="tab10", vmin=0, vmax=9,
              aspect="auto", extent=EXTENT, interpolation="nearest")


def examples(ds, out):
    """Evenly spread images with anomalies (image above its class mask) and two normal ones."""
    samples = ds["samples"]
    anomalous = [int(s["array_index"]) for s in samples if not s["is_normal"]]
    normal = [int(s["array_index"]) for s in samples if s["is_normal"]]
    picked = [anomalous[k] for k in np.linspace(0, len(anomalous) - 1, min(4, len(anomalous))).astype(int)]
    picked += normal[:2]
    fig, axes = plt.subplots(2, len(picked), figsize=(3.2 * len(picked), 6.4), squeeze=False)
    for col, i in enumerate(picked):
        show_image(axes[0, col], ds["images"][i], samples[i]["classes"].replace(";", ", ") or "normal")
        show_mask(axes[1, col], ds["masks"][i])
    axes[1, 0].set_xlabel("Frequency [MHz]")
    axes[0, 0].set_ylabel("Time [ms]")
    # Every panel must be at least 400 pixels wide and high, or 1-pixel lines vanish from the masks
    return save(fig, out, "examples.png", dpi=200)


def visibility_vs_isr(ds, out):
    """Share of visible anomalies in every 5 dB isr bin, per class and for all."""
    rows = ds["anomalies"]
    edges = np.arange(np.floor(min(r["isr"] for r in rows) / 5) * 5,
                      max(r["isr"] for r in rows) + 5, 5)
    centres = (edges[:-1] + edges[1:]) / 2
    fig, ax = plt.subplots(figsize=(8, 4.5))
    groups = [("all", rows)] + [(name, [r for r in rows if r["type"] == name])
                                for name in sorted({r["type"] for r in rows})]
    for name, group in groups:
        isr = np.array([r["isr"] for r in group])
        visible = np.array([r["visible"] for r in group])
        shares = [visible[(isr >= lo) & (isr < hi)].mean() if np.any((isr >= lo) & (isr < hi))
                  else np.nan for lo, hi in zip(edges[:-1], edges[1:])]
        ax.plot(centres, 100 * np.array(shares), marker="o",
                linewidth=3 if name == "all" else 1, color="black" if name == "all" else None,
                label=name)
    ax.set_xlabel("ISR [dB]")
    ax.set_ylabel("visible anomalies [%]")
    ax.set_ylim(-5, 105)
    ax.legend(fontsize=8)
    return save(fig, out, "visibility_vs_isr.png")


def mask_sizes(ds, out):
    """Pixels of each visible anomaly's mask, per class (log scale)."""
    rows = [r for r in ds["anomalies"] if r["visible"]]
    names = sorted({r["type"] for r in rows})
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.boxplot([[r["mask_pixels"] for r in rows if r["type"] == name] for name in names])
    ax.set_xticks(range(1, len(names) + 1), names)
    ax.set_yscale("log")
    ax.set_ylabel("mask pixels per anomaly")
    return save(fig, out, "mask_sizes.png")


def positions(ds, out):
    """Where the visible anomalies are: centre of their box in frequency and in time."""
    rows = [r for r in ds["anomalies"] if r["visible"]]
    freq = [(float(r["f_lo_hz"]) + float(r["f_hi_hz"])) / 2e6 for r in rows]
    time = [(float(r["t_start_s"]) + float(r["t_end_s"])) / 2e-3 for r in rows]
    fig, (ax_f, ax_t) = plt.subplots(1, 2, figsize=(10, 4))
    ax_f.hist(freq, bins=24, range=(-24, 24))
    ax_f.set_xlabel("box centre frequency [MHz]")
    ax_t.hist(time, bins=21, range=(0, 21.1))
    ax_t.set_xlabel("box centre time [ms]")
    ax_f.set_ylabel("visible anomalies")
    return save(fig, out, "positions.png")


def pixel_fractions(ds, out):
    """Share of anomalous pixels in every image with anomalies."""
    anomalous = [int(s["array_index"]) for s in ds["samples"] if not s["is_normal"]]
    pixels = np.prod(ds["masks"].shape[1:])
    fractions = [100 * np.count_nonzero(ds["masks"][i]) / pixels for i in anomalous]
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(fractions, bins=40)
    ax.set_xlabel("anomalous pixels in the image [%]")
    ax.set_ylabel("images with anomalies")
    return save(fig, out, "pixel_fractions.png")


def write_figures(ds, out):
    """All figures into the folder `out`. Returns (title, file name) pairs for REPORT.md."""
    figures = [("Examples: images and class masks", examples(ds, out))]
    if ds["anomalies"]:
        figures += [("Visible anomalies per ISR", visibility_vs_isr(ds, out)),
                    ("Mask size per class", mask_sizes(ds, out)),
                    ("Where the anomalies are", positions(ds, out)),
                    ("Anomalous pixels per image", pixel_fractions(ds, out))]
    return figures
