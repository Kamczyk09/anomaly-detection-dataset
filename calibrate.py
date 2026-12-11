"""Difficulty calibration: at which ISR do anomalies become visible, and how often do they overlap?

For each ISR mode one dataset is rendered with a very wide ISR range, every class equally likely,
1 to 5 anomalies per image and no normal images. From it:
    - the share of visible anomalies per ISR bin and class, and the ISR where 10%, 50% and 90%
      of a class are visible: a sensible ISR range spans these points
    - per number of anomalies in an image: how many visible anomalies are partly covered by
      another one, and how many pixels are anomalous

Everything else comes from configs/v1.toml. Results go to data/calibration/:
    <mode>/          the rendered dataset (with its report)
    summary.json     the numbers above

Usage:
    python calibrate.py --n 600 --workers 5
"""
import argparse
import json
from pathlib import Path

import numpy as np

from catalogue import load_catalogue
from pipeline import load_config
from render import render_dataset
from report import load_dataset, won_pixels
from scenes import sample_scenes, write_scenes

OUT = Path("data/calibration")

# ISR range and bin width per mode, chosen wide enough to reach 0% and 100% visible
MODES = {"global": {"isr_from_db": -60.0, "isr_to_db": 10.0, "bin_db": 5.0},
         "local": {"isr_from_db": -25.0, "isr_to_db": 10.0, "bin_db": 2.5}}


def calibration_config(base_text, mode):
    """Text of configs/v1.toml with the calibration settings replaced, line by line."""
    m = MODES[mode]
    replacements = {
        "isr_mode =": f'isr_mode = "{mode}"',
        "isr_db =": f'isr_db = {{ dist = "uniform", min = {m["isr_from_db"]}, max = {m["isr_to_db"]} }}',
        "p_normal =": "p_normal = 0.0",
        "num_anomalies =": 'num_anomalies = { dist = "choice", values = [1, 2, 3, 4, 5] }',
        "isr_global_db =": "",          # pulses use the same wide range as the other classes
    }
    lines = []
    in_class_weights = False
    for line in base_text.splitlines():
        if line.startswith("["):
            in_class_weights = line.strip() == "[scene.class_weights]"
        key = next((k for k in replacements if line.startswith(k)), None)
        if key is not None:
            line = replacements[key]
        elif in_class_weights and "=" in line:
            line = line.split("=")[0] + "= 1.0"         # every class equally likely
        lines.append(line)
    return "\n".join(lines) + "\n"


def crossing(centres, shares, level):
    """ISR where the visible share first reaches `level`, by linear interpolation; None if never."""
    for k in range(len(shares)):
        if shares[k] >= level:
            if k == 0:
                return float(centres[0])
            fraction = (level - shares[k - 1]) / (shares[k] - shares[k - 1])
            return float(centres[k - 1] + fraction * (centres[k] - centres[k - 1]))
    return None


def visibility(rows, mode):
    """Visible share per ISR bin for every class and for all classes, and the 10/50/90% points."""
    m = MODES[mode]
    edges = np.arange(m["isr_from_db"], m["isr_to_db"] + m["bin_db"] / 2, m["bin_db"])
    centres = (edges[:-1] + edges[1:]) / 2
    groups = {"all": rows}
    for name in sorted({r["type"] for r in rows}):
        groups[name] = [r for r in rows if r["type"] == name]
    result = {"bin_centres_db": centres.tolist(), "classes": {}}
    for name, group in groups.items():
        isr = np.array([r["isr"] for r in group])
        visible = np.array([r["visible"] for r in group])
        shares, counts = [], []
        for low, high in zip(edges[:-1], edges[1:]):
            in_bin = (isr >= low) & (isr < high)
            counts.append(int(in_bin.sum()))
            shares.append(float(visible[in_bin].mean()) if in_bin.any() else float("nan"))
        result["classes"][name] = {
            "visible_share": shares, "count": counts,
            "isr_10_db": crossing(centres, shares, 0.1),
            "isr_50_db": crossing(centres, shares, 0.5),
            "isr_90_db": crossing(centres, shares, 0.9)}
    return result


def crowding(ds):
    """Per number of anomalies in an image: overlap among visible anomalies, anomalous pixels."""
    covered = [won < r["mask_pixels"] for r, won in zip(ds["anomalies"], won_pixels(ds))]
    count_of = {s["sample_id"]: int(s["num_anomalies"]) for s in ds["samples"]}
    pixels = np.prod(ds["masks"].shape[1:])
    result = {}
    for n in sorted(set(count_of.values())):
        visible = [c for r, c in zip(ds["anomalies"], covered)
                   if count_of[r["sample_id"]] == n and r["visible"]]
        images = [int(s["array_index"]) for s in ds["samples"] if int(s["num_anomalies"]) == n]
        shares = [np.count_nonzero(ds["masks"][i]) / pixels for i in images]
        result[str(n)] = {"images": len(images),
                          "visible_partly_covered_share": float(np.mean(visible)) if visible else 0.0,
                          "anomalous_pixel_share": float(np.mean(shares))}
    return result


def run_mode(mode, n, seed, workers, captures):
    """Render the calibration dataset of one ISR mode (skipped if it is already finished)."""
    folder = OUT / mode
    if not (folder / "build_report.json").exists():
        config_path = OUT / f"{mode}.toml"
        config_path.write_text(calibration_config(Path("configs/v1.toml").read_text(), mode))
        scenes_path = OUT / f"{mode}.jsonl"
        write_scenes(sample_scenes(n, captures, load_config(config_path), seed), scenes_path)
        render_dataset(scenes_path, config_path, folder, workers)
    ds = load_dataset(folder)
    return {"isr_range_db": [MODES[mode]["isr_from_db"], MODES[mode]["isr_to_db"]],
            "samples": len(ds["samples"]),
            "anomalies": len(ds["anomalies"]),
            "visibility": visibility(ds["anomalies"], mode),
            "crowding": crowding(ds)}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n", type=int, default=600, help="images per mode")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--catalogue", default="data/catalogue.csv")
    args = parser.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    captures = load_catalogue(args.catalogue)
    summary = {mode: run_mode(mode, args.n, args.seed, args.workers, captures) for mode in MODES}
    with open(OUT / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    for mode, result in summary.items():
        print(f"\n{mode}: ISR where 10% / 50% / 90% of the anomalies are visible")
        for name, c in result["visibility"]["classes"].items():
            print(f"  {name:12s} {c['isr_10_db']} / {c['isr_50_db']} / {c['isr_90_db']}")
    print(f"\nwritten {OUT / 'summary.json'}")


if __name__ == "__main__":
    main()
