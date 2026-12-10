"""Render scenes.jsonl into a dataset folder: images, masks and tables.

Output (row i of every .npy array belongs to row i of samples.csv):
    images.npy         (n, 400, 400) spectrograms, power in dB, rows = time, columns = frequency
    masks.npy          (n, 400, 400) uint8 class id per pixel, 0 = background
    instances.npy      (n, 400, 400) uint8 anomaly number per pixel (anomaly_index + 1), 0 = background
    samples.csv        one row per image
    anomalies.csv      one row per inserted anomaly, visible or not. mask_pixels and the box
                       describe the anomaly's own mask; where anomalies overlap, instances.npy
                       and masks.npy give each pixel to only one of them, so they may show fewer
    scenes.jsonl       copy of the scenes, so every sample can be rendered again
    config.toml        copy of the config
    build_report.json  code version, library versions, counts

Usage:
    python render.py --scenes data/scenes.jsonl --config configs/v1.toml --out data/dataset_v1
"""
import argparse
import csv
import json
import shutil
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import scipy

from pipeline import load_config, render_scene
from scenes import read_scenes
from spectrogram import SIDE

SAMPLE_COLUMNS = ["array_index", "sample_id", "source_capture", "band", "is_normal",
                  "num_anomalies", "num_visible", "classes"]
ANOMALY_COLUMNS = ["sample_id", "anomaly_index", "type", "class_id", "isr", "visible",
                   "mask_pixels", "x0", "y0", "x1", "y1", "f_lo_hz", "f_hi_hz", "t_start_s",
                   "t_end_s", "params_json"]
LABEL_KEYS = ["type", "class_id", "isr", "visible", "mask_pixels", "x0", "y0", "x1", "y1",
              "f_lo_hz", "f_hi_hz", "t_start_s", "t_end_s"]


def sample_row(array_index, sample):
    anomalies = sample["anomalies"]
    return {"array_index": array_index,
            "sample_id": sample["sample_id"],
            "source_capture": sample["source_capture"],
            "band": sample["band"],
            "is_normal": sample["is_normal"],
            "num_anomalies": len(anomalies),
            "num_visible": sum(a["visible"] for a in anomalies),
            "classes": ";".join(a["type"] for a in anomalies)}


def anomaly_rows(sample):
    """One row per anomaly. Columns shared by all classes are separate; the parameters of the
    class (different for every class) go into params_json. An invisible anomaly has no box."""
    rows = []
    for index, anomaly in enumerate(sample["anomalies"]):
        row = {"sample_id": sample["sample_id"], "anomaly_index": index}
        row.update({key: anomaly.get(key, "") for key in LABEL_KEYS})
        params = {k: v for k, v in anomaly.items() if k not in LABEL_KEYS}
        row["params_json"] = json.dumps(params)
        rows.append(row)
    return rows


def write_csv(rows, columns, path):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def git_revision():
    """Commit of this code, with '+uncommitted' if files were changed since; '' without git."""
    here = Path(__file__).parent
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=here, capture_output=True,
                                text=True, check=True).stdout.strip()
        changed = subprocess.run(["git", "status", "--porcelain"], cwd=here, capture_output=True,
                                 text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return ""
    return commit + ("+uncommitted" if changed else "")


def build_report(sample_rows, anomaly_rows_all, seconds):
    return {"created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "git_revision": git_revision(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "num_samples": len(sample_rows),
            "num_normal": sum(row["is_normal"] for row in sample_rows),
            "num_anomalies": len(anomaly_rows_all),
            "num_visible_anomalies": sum(bool(row["visible"]) for row in anomaly_rows_all),
            "render_seconds": round(seconds, 1)}


def render_dataset(scenes_path, config_path, out):
    """Render every scene of scenes_path into the folder `out`, which must not exist yet."""
    out = Path(out)
    out.mkdir(parents=True)                  # refuses to mix with an earlier dataset
    cfg = load_config(config_path)
    scenes = read_scenes(scenes_path)
    shutil.copy(scenes_path, out / "scenes.jsonl")
    shutil.copy(config_path, out / "config.toml")

    # Written image by image straight to disk, so the dataset never has to fit in memory
    shape = (len(scenes), SIDE, SIDE)
    image_dtype = np.dtype(cfg["output"]["image_dtype"])
    images = np.lib.format.open_memmap(out / "images.npy", mode="w+", dtype=image_dtype,
                                       shape=shape)
    masks = np.lib.format.open_memmap(out / "masks.npy", mode="w+", dtype=np.uint8, shape=shape)
    instances = np.lib.format.open_memmap(out / "instances.npy", mode="w+", dtype=np.uint8,
                                          shape=shape)

    sample_rows, anomaly_rows_all = [], []
    started = time.time()
    for i, scene in enumerate(scenes):
        sample = render_scene(scene, cfg)
        images[i] = sample["image_db"]
        masks[i] = sample["semantic_mask"]
        instances[i] = sample["instance_mask"]
        sample_rows.append(sample_row(i, sample))
        anomaly_rows_all.extend(anomaly_rows(sample))
        print(f"\r{i + 1}/{len(scenes)} rendered", end="", flush=True)
    print()
    for array in (images, masks, instances):
        array.flush()

    write_csv(sample_rows, SAMPLE_COLUMNS, out / "samples.csv")
    write_csv(anomaly_rows_all, ANOMALY_COLUMNS, out / "anomalies.csv")
    report = build_report(sample_rows, anomaly_rows_all, time.time() - started)
    with open(out / "build_report.json", "w") as f:
        json.dump(report, f, indent=2)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--scenes", default="data/scenes.jsonl")
    parser.add_argument("--config", default="configs/v1.toml")
    parser.add_argument("--out", required=True, help="new folder for the dataset")
    args = parser.parse_args()
    report = render_dataset(args.scenes, args.config, args.out)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
