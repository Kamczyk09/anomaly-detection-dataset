"""Report of a rendered dataset: statistics and figures for the people who use it.

Writes <dataset>/report/:
    REPORT.md      statistics in tables, with the figures, for reading
    report.json    the same statistics, for programs
    *.png          figures (made by report_figures.py)

render.py writes the report at the end of every run. To write it again:
    python report.py --dataset data/dataset_v3
"""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np

from pipeline import load_config
from spectrogram import COUNTS_PER_DB, stored_to_db

SMALL_MASK_PIXELS = 10      # an anomaly visible in fewer pixels is "barely visible"
ISR_BIN_DB = 5              # width of the isr bins in the tables
MAX_IMAGES_FOR_VALUES = 500  # image value percentiles are taken from at most this many images


ISR_DEFINITIONS = {
    "global": "anomaly power while it is on / average power of the whole recording.",
    "local": "anomaly power / background power, over the pixels holding most of the anomaly's energy.",
    "band": "anomaly power / a fixed level of the band (`[power.band_level_db]` in `config.toml`), "
            "the same for quiet and busy recordings of that band.",
}


def read_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def load_dataset(folder):
    """Everything a report needs. The arrays are opened from disk, not loaded into memory."""
    folder = Path(folder)
    samples = read_csv(folder / "samples.csv")
    anomalies = read_csv(folder / "anomalies.csv")
    for row in samples:
        row["is_normal"] = row["is_normal"] == "True"
    for row in anomalies:
        row["visible"] = row["visible"] == "True"
        row["isr"] = float(row["isr"])
        row["mask_pixels"] = int(row["mask_pixels"])
    with open(folder / "build_report.json") as f:
        build = json.load(f)
    return {"folder": folder,
            "images": np.load(folder / "images.npy", mmap_mode="r"),
            "masks": np.load(folder / "masks.npy", mmap_mode="r"),
            "instances": np.load(folder / "instances.npy", mmap_mode="r"),
            "samples": samples,
            "anomalies": anomalies,
            "cfg": load_config(folder / "config.toml"),
            "build": build}


def share(part, whole):
    """part / whole, or 0 when there is nothing to divide."""
    return part / whole if whole else 0.0


def dataset_section(ds):
    cfg, build, images = ds["cfg"], ds["build"], ds["images"]
    return {"folder": str(ds["folder"]),
            "created": build["created"],
            "git_revision": build["git_revision"],
            "num_samples": len(ds["samples"]),
            "image_shape": list(images.shape[1:]),
            "image_dtype": str(images.dtype),
            "isr_mode": cfg["power"]["isr_mode"],
            "mask_threshold_db": cfg["labels"]["mask_threshold_db"],
            "p_normal_in_config": cfg["scene"]["p_normal"]}


def image_section(ds):
    samples = ds["samples"]
    normal = sum(s["is_normal"] for s in samples)
    no_visible = sum(not s["is_normal"] and int(s["num_visible"]) == 0 for s in samples)
    per_image = Counter(int(s["num_anomalies"]) for s in samples if not s["is_normal"])
    return {"normal": normal,
            "normal_share": share(normal, len(samples)),
            "anomalous": len(samples) - normal,
            "anomalous_share": share(len(samples) - normal, len(samples)),
            "anomalous_but_nothing_visible": no_visible,
            "anomalies_per_anomalous_image": {str(k): per_image[k] for k in sorted(per_image)}}


def won_pixels(ds):
    """For every anomaly row: pixels it holds in instances.npy (where it is the strongest)."""
    index_of = {int(s["sample_id"]): int(s["array_index"]) for s in ds["samples"]}
    counts = []
    for row in ds["anomalies"]:
        instance = ds["instances"][index_of[int(row["sample_id"])]]
        counts.append(int(np.sum(instance == int(row["anomaly_index"]) + 1)))
    return counts


def anomaly_section(ds):
    rows = ds["anomalies"]
    visible = [r for r in rows if r["visible"]]
    small = sum(r["mask_pixels"] < SMALL_MASK_PIXELS for r in visible)
    covered = sum(won < r["mask_pixels"] for r, won in zip(rows, won_pixels(ds)) if r["visible"])
    return {"total": len(rows),
            "visible": len(visible),
            "visible_share": share(len(visible), len(rows)),
            "invisible": len(rows) - len(visible),
            "invisible_share": share(len(rows) - len(visible), len(rows)),
            f"visible_in_fewer_than_{SMALL_MASK_PIXELS}_pixels": small,
            "partly_covered_by_another_anomaly": covered}


def pixel_counts(ds):
    """Anomalous pixels per image, and pixels per class id over the whole dataset."""
    per_image = np.zeros(len(ds["masks"]), dtype=np.int64)
    per_class = np.zeros(256, dtype=np.int64)
    for i in range(len(ds["masks"])):
        mask = np.asarray(ds["masks"][i])
        per_image[i] = np.count_nonzero(mask)
        per_class += np.bincount(mask.ravel(), minlength=256)
    return per_image, per_class


def pixel_section(ds, per_image):
    pixels_per_image = int(np.prod(ds["masks"].shape[1:]))
    anomalous = np.array([not s["is_normal"] for s in ds["samples"]])
    fractions = per_image / pixels_per_image
    in_anomalous = fractions[anomalous]
    return {"anomalous_share_all_images": share(per_image.sum(), pixels_per_image * len(per_image)),
            "anomalous_share_anomalous_images": float(in_anomalous.mean()) if len(in_anomalous) else 0.0,
            "per_anomalous_image_median": float(np.median(in_anomalous)) if len(in_anomalous) else 0.0,
            "per_anomalous_image_max": float(in_anomalous.max()) if len(in_anomalous) else 0.0}


def class_section(ds, per_class):
    rows = ds["anomalies"]
    all_pixels = per_class[1:].sum()
    classes = {}
    for name in sorted({r["type"] for r in rows}):
        of_class = [r for r in rows if r["type"] == name]
        visible = [r for r in of_class if r["visible"]]
        class_id = int(of_class[0]["class_id"])
        classes[name] = {"class_id": class_id,
                         "count": len(of_class),
                         "share_of_anomalies": share(len(of_class), len(rows)),
                         "visible_share": share(len(visible), len(of_class)),
                         "median_mask_pixels_when_visible":
                             float(np.median([r["mask_pixels"] for r in visible])) if visible else 0.0,
                         "share_of_anomalous_pixels": share(per_class[class_id], all_pixels)}
    return classes


def isr_section(ds):
    """Visibility per isr bin: how hard the anomalies are."""
    bins = Counter()
    visible = Counter()
    for r in ds["anomalies"]:
        low = int(np.floor(r["isr"] / ISR_BIN_DB) * ISR_BIN_DB)
        bins[low] += 1
        visible[low] += r["visible"]
    return [{"isr_from_db": low, "isr_to_db": low + ISR_BIN_DB, "count": bins[low],
             "visible_share": share(visible[low], bins[low])} for low in sorted(bins)]


def band_section(ds):
    bands = {}
    for band in sorted({s["band"] for s in ds["samples"]}):
        in_band = [s for s in ds["samples"] if s["band"] == band]
        ids = {s["sample_id"] for s in in_band}
        rows = [r for r in ds["anomalies"] if r["sample_id"] in ids]
        bands[band] = {"images": len(in_band),
                       "normal_share": share(sum(s["is_normal"] for s in in_band), len(in_band)),
                       "anomalies": len(rows),
                       "visible_share": share(sum(r["visible"] for r in rows), len(rows))
                       if rows else None}
    return bands


def capture_section(ds):
    uses = Counter(s["source_capture"] for s in ds["samples"])
    return {"unique_captures": len(uses), "most_uses_of_one_capture": max(uses.values())}


def value_section(ds):
    """Image values in dB, to choose a normalisation. Taken from evenly spread images: the
    1st and 99th percentile of every image, and how much they change from image to image."""
    n = len(ds["images"])
    picked = np.linspace(0, n - 1, min(n, MAX_IMAGES_FOR_VALUES)).astype(int)
    p1, p99, low, high = [], [], np.inf, -np.inf
    for i in picked:
        image = stored_to_db(ds["images"][i])
        p1.append(np.percentile(image, 1))
        p99.append(np.percentile(image, 99))
        low, high = min(low, image.min()), max(high, image.max())
    return {"from_images": len(picked), "min": float(low), "max": float(high),
            "p1_per_image_from": float(min(p1)), "p1_per_image_to": float(max(p1)),
            "p99_per_image_from": float(min(p99)), "p99_per_image_to": float(max(p99))}


def compute_statistics(ds):
    per_image, per_class = pixel_counts(ds)
    return {"dataset": dataset_section(ds),
            "images": image_section(ds),
            "anomalies": anomaly_section(ds),
            "pixels": pixel_section(ds, per_image),
            "classes": class_section(ds, per_class),
            "isr": isr_section(ds),
            "bands": band_section(ds),
            "captures": capture_section(ds),
            "image_values_db": value_section(ds)}


def pct(x):
    return f"{100 * x:.1f}%"


def markdown(stats, figures):
    """REPORT.md text."""
    d, im, an, px = stats["dataset"], stats["images"], stats["anomalies"], stats["pixels"]
    small_key = f"visible_in_fewer_than_{SMALL_MASK_PIXELS}_pixels"
    lines = [
        f"# Dataset report: `{Path(d['folder']).name}`",
        "",
        f"Created {d['created']} from code `{d['git_revision'] or 'unknown'}`. "
        f"{d['num_samples']} images of {d['image_shape'][0]} x {d['image_shape'][1]} pixels "
        f"({d['image_dtype']}; rows = time, columns = frequency).",
        "",
        "## Files",
        "",
        "| file | content |",
        "|---|---|",
        f"| `images.npy` | spectrograms in the format of the WASD images; uint16: value / {COUNTS_PER_DB:.3f} = dB |",
        "| `masks.npy` | class id per pixel, 0 = background |",
        "| `instances.npy` | anomaly per pixel (`anomaly_index` + 1 in `anomalies.csv`), 0 = background |",
        "| `samples.csv` | one row per image; row i belongs to index i of every `.npy` array |",
        "| `anomalies.csv` | one row per inserted anomaly, linked to `samples.csv` by `sample_id` |",
        "| `scenes.jsonl`, `config.toml` | everything needed to render any sample again |",
        "",
        "## Definitions",
        "",
        f"- **Normal image**: no anomaly was inserted.",
        f"- **Visible anomaly**: at least one pixel where the anomaly is more than "
        f"{d['mask_threshold_db']} dB above the background. Invisible anomalies are still in "
        f"`anomalies.csv`, without a box, and make their image not normal.",
        f"- **ISR** (isr_mode = `{d['isr_mode']}`): "
        + ISR_DEFINITIONS[d["isr_mode"]],
        "",
        "## Images",
        "",
        "| | count | share |",
        "|---|---:|---:|",
        f"| normal | {im['normal']} | {pct(im['normal_share'])} |",
        f"| with anomalies | {im['anomalous']} | {pct(im['anomalous_share'])} |",
        f"| with anomalies, but none visible | {im['anomalous_but_nothing_visible']} | "
        f"{pct(share(im['anomalous_but_nothing_visible'], d['num_samples']))} |",
        "",
        "Anomalies per image with anomalies: "
        + ", ".join(f"{k}: {v}" for k, v in im["anomalies_per_anomalous_image"].items()) + ".",
        "",
        "## Anomalies",
        "",
        "| | count | share |",
        "|---|---:|---:|",
        f"| all | {an['total']} | 100% |",
        f"| visible | {an['visible']} | {pct(an['visible_share'])} |",
        f"| invisible | {an['invisible']} | {pct(an['invisible_share'])} |",
        f"| visible in fewer than {SMALL_MASK_PIXELS} pixels | {an[small_key]} | "
        f"{pct(share(an[small_key], an['total']))} |",
        f"| visible, partly covered by another anomaly | {an['partly_covered_by_another_anomaly']} | "
        f"{pct(share(an['partly_covered_by_another_anomaly'], an['total']))} |",
        "",
        "## Anomalous pixels",
        "",
        f"- Over all images: **{pct(px['anomalous_share_all_images'])}** of pixels are anomalous.",
        f"- Over images with anomalies: {pct(px['anomalous_share_anomalous_images'])} on average "
        f"(median {pct(px['per_anomalous_image_median'])}, largest {pct(px['per_anomalous_image_max'])}).",
        "",
        "## Classes",
        "",
        "| class | id | anomalies | share | visible | median pixels when visible | share of anomalous pixels |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, c in stats["classes"].items():
        lines.append(f"| {name} | {c['class_id']} | {c['count']} | {pct(c['share_of_anomalies'])} | "
                     f"{pct(c['visible_share'])} | {c['median_mask_pixels_when_visible']:.0f} | "
                     f"{pct(c['share_of_anomalous_pixels'])} |")
    lines += ["", "## Difficulty: visibility per ISR", "",
              "| ISR [dB] | anomalies | visible |", "|---|---:|---:|"]
    for b in stats["isr"]:
        lines.append(f"| {b['isr_from_db']} to {b['isr_to_db']} | {b['count']} | "
                     f"{pct(b['visible_share'])} |")
    lines += ["", "## Bands", "", "| band | images | normal | anomalies | visible |",
              "|---|---:|---:|---:|---:|"]
    for band, b in stats["bands"].items():
        visible = "-" if b["visible_share"] is None else pct(b["visible_share"])
        lines.append(f"| {band} | {b['images']} | {pct(b['normal_share'])} | {b['anomalies']} | "
                     f"{visible} |")
    cap, val = stats["captures"], stats["image_values_db"]
    lines += ["", "## Backgrounds", "",
              f"{cap['unique_captures']} different recordings; the most used one is the background "
              f"of {cap['most_uses_of_one_capture']} image(s). When splitting into training and test "
              f"data, keep all images of one recording (`source_capture`) on the same side; "
              f"recordings close in time or from one band can also look alike.",
              "", "## Image values", "",
              f"Power in dB, from {val['from_images']} images: from {val['min']:.1f} to "
              f"{val['max']:.1f}. The 1st percentile of an image (the noise floor) lies between "
              f"{val['p1_per_image_from']:.1f} and {val['p1_per_image_to']:.1f}; its 99th percentile "
              f"(the strongest signals) between {val['p99_per_image_from']:.1f} and "
              f"{val['p99_per_image_to']:.1f}, depending on how busy the band was. Normalising each "
              f"image by its own percentiles removes these differences between recordings; one "
              f"fixed range for all images keeps them."]
    if figures:
        lines += ["", "## Figures", ""]
        for title, name in figures:
            lines += [f"### {title}", "", f"![{title}]({name})", ""]
    return "\n".join(lines) + "\n"


def write_report(folder, figures=True):
    """Compute the statistics of the dataset in `folder` and write <folder>/report/."""
    ds = load_dataset(folder)
    stats = compute_statistics(ds)
    out = Path(folder) / "report"
    out.mkdir(exist_ok=True)
    with open(out / "report.json", "w") as f:
        json.dump(stats, f, indent=2)
    made = []
    if figures:
        from report_figures import write_figures   # matplotlib only for the figures
        made = write_figures(ds, out)
    (out / "REPORT.md").write_text(markdown(stats, made))
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset", required=True, help="folder made by render.py")
    parser.add_argument("--no-figures", action="store_true")
    args = parser.parse_args()
    write_report(args.dataset, figures=not args.no_figures)
    print(f"written {Path(args.dataset) / 'report' / 'REPORT.md'}")


if __name__ == "__main__":
    main()
