"""Render scenes.jsonl into a dataset folder: images, masks and tables.

The scenes are split into shards of [output] shard_size samples, rendered by --workers processes
in parallel. Every shard is written to a temporary folder and renamed when complete, so an
interrupted run can be continued with the same command: finished shards are skipped. When all
shards are done they are joined into the files below and removed.

Output (row i of every .npy array belongs to row i of samples.csv):
    images.npy         (n, 400, 400) spectrograms, rows = time, columns = frequency; uint16
                       in WASD counts (value / 336.08 = dB), or dB if image_dtype is a float
    masks.npy          (n, 400, 400) uint8 class id per pixel, 0 = background
    instances.npy      (n, 400, 400) uint8 anomaly number per pixel (anomaly_index + 1), 0 = background
    samples.csv        one row per image
    anomalies.csv      one row per inserted anomaly, visible or not. mask_pixels and the box
                       describe the anomaly's own mask; where anomalies overlap, instances.npy
                       and masks.npy give each pixel to only one of them, so they may show fewer
    scenes.jsonl       copy of the scenes, so every sample can be rendered again
    config.toml        copy of the config
    build_report.json  code version, library versions, counts
    report/            statistics and figures for the users of the dataset (report.py)

Usage:
    python render.py --scenes data/scenes.jsonl --config configs/v3.toml --out data/dataset_v3 --workers 4

Every worker needs about 0.5 GB of memory.
"""
import argparse
import csv
import filecmp
import json
import multiprocessing
import os
import shutil
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import scipy

from pipeline import load_config, render_scene
from report import write_report
from scenes import read_scenes
from spectrogram import SIDE, db_to_stored

SAMPLE_COLUMNS = ["array_index", "sample_id", "source_capture", "band", "isr_level_db", "is_normal",
                  "num_anomalies", "num_visible", "classes"]
ANOMALY_COLUMNS = ["sample_id", "anomaly_index", "type", "class_id", "isr", "visible",
                   "mask_pixels", "x0", "y0", "x1", "y1", "f_lo_hz", "f_hi_hz", "t_start_s",
                   "t_end_s", "params_json"]
ARRAYS = ["images", "masks", "instances"]
LABEL_KEYS = ["type", "class_id", "isr", "visible", "mask_pixels", "x0", "y0", "x1", "y1",
              "f_lo_hz", "f_hi_hz", "t_start_s", "t_end_s"]


def sample_row(array_index, sample):
    anomalies = sample["anomalies"]
    return {"array_index": array_index,
            "sample_id": sample["sample_id"],
            "source_capture": sample["source_capture"],
            "band": sample["band"],
            "isr_level_db": sample.get("isr_level_db", ""),     # only in the full test set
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


def build_report(sample_rows, anomaly_rows_all, seconds, workers, shard_size):
    return {"created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "git_revision": git_revision(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "num_samples": len(sample_rows),
            "num_normal": sum(row["is_normal"] for row in sample_rows),
            "num_anomalies": len(anomaly_rows_all),
            "num_visible_anomalies": sum(bool(row["visible"]) for row in anomaly_rows_all),
            "workers": workers,
            "shard_size": shard_size,
            "render_seconds_last_run": round(seconds, 1)}


def shard_folder(out, shard_index):
    return Path(out) / "shards" / f"shard_{shard_index:05d}"


def open_arrays(folder, n, image_dtype, mode):
    """images, masks and instances .npy files of n samples, opened straight on disk."""
    shape = (n, SIDE, SIDE)
    dtypes = {"images": image_dtype, "masks": np.uint8, "instances": np.uint8}
    return {name: np.lib.format.open_memmap(Path(folder) / f"{name}.npy", mode=mode,
                                            dtype=dtypes[name], shape=shape)
            for name in ARRAYS}


def render_shard(task):
    """Render one shard into a temporary folder, then rename it: a shard folder without
    '.tmp' is always complete. task = (out, shard_index, first_index, scenes, cfg)."""
    out, shard_index, first_index, scenes, cfg = task
    final = shard_folder(out, shard_index)
    temporary = final.with_name(final.name + ".tmp")
    temporary.mkdir(parents=True)
    arrays = open_arrays(temporary, len(scenes), np.dtype(cfg["output"]["image_dtype"]), "w+")
    sample_rows, anomaly_rows_all = [], []
    for i, scene in enumerate(scenes):
        sample = render_scene(scene, cfg)
        arrays["images"][i] = db_to_stored(sample["image_db"], cfg["output"]["image_dtype"])
        arrays["masks"][i] = sample["semantic_mask"]
        arrays["instances"][i] = sample["instance_mask"]
        sample_rows.append(sample_row(first_index + i, sample))
        anomaly_rows_all.extend(anomaly_rows(sample))
    for array in arrays.values():
        array.flush()
    write_csv(sample_rows, SAMPLE_COLUMNS, temporary / "samples.csv")
    write_csv(anomaly_rows_all, ANOMALY_COLUMNS, temporary / "anomalies.csv")
    temporary.rename(final)
    return shard_index


def prepare_output(scenes_path, config_path, out):
    """Copy the scenes and config into a new `out`, or check that an unfinished `out` was
    started with the very same files, so a run can only be continued, never mixed."""
    out = Path(out)
    if (out / "build_report.json").exists():
        raise FileExistsError(f"{out} is a finished dataset")
    if not (out / "scenes.jsonl").exists():          # a new dataset
        out.mkdir(parents=True, exist_ok=True)
        shutil.copy(config_path, out / "config.toml")
        shutil.copy(scenes_path, out / "scenes.jsonl")   # last: its presence means both are there
        return
    for given, kept in [(scenes_path, out / "scenes.jsonl"), (config_path, out / "config.toml")]:
        if not kept.exists() or not filecmp.cmp(given, kept, shallow=False):
            raise ValueError(f"{out} was started with a different {kept.name}")
    for leftover in (out / "shards").glob("*.tmp"):   # shards cut off by an interruption
        shutil.rmtree(leftover)


def shard_tasks(out, scenes, cfg, shard_indices):
    shard_size = cfg["output"]["shard_size"]
    return [(out, k, k * shard_size, scenes[k * shard_size:(k + 1) * shard_size], cfg)
            for k in shard_indices]


def render_shards(out, scenes, cfg, shard_indices, workers):
    """Render the given shards with `workers` processes; prints progress as shards finish.

    This loop over shards is the only place where the code runs in parallel.
    """
    tasks = shard_tasks(out, scenes, cfg, shard_indices)
    started = time.time()
    if workers == 1:
        finished = map(render_shard, tasks)
    else:
        # "spawn": every worker starts a fresh Python. The default "fork" copies the parent,
        # which can hang when the parent uses threads (e.g. inside a notebook or pytest)
        pool = multiprocessing.get_context("spawn").Pool(workers)
        finished = pool.imap_unordered(render_shard, tasks)
    for done, shard_index in enumerate(finished, start=1):
        elapsed = time.time() - started
        left = elapsed / done * (len(tasks) - done)
        print(f"shard {shard_index} done ({done}/{len(tasks)}), "
              f"{elapsed / 60:.1f} min so far, about {left / 60:.1f} min left", flush=True)
    if workers > 1:
        pool.close()
        pool.join()


def join_shards(out, n, cfg):
    """Join all shards into the final arrays and tables. Returns (sample rows, anomaly rows)."""
    shard_size = cfg["output"]["shard_size"]
    final = open_arrays(out, n, np.dtype(cfg["output"]["image_dtype"]), "w+")
    sample_rows, anomaly_rows_all = [], []
    for k in range((n + shard_size - 1) // shard_size):
        folder = shard_folder(out, k)
        for name in ARRAYS:
            part = np.load(folder / f"{name}.npy", mmap_mode="r")
            final[name][k * shard_size: k * shard_size + len(part)] = part
        with open(folder / "samples.csv", newline="") as f:
            sample_rows.extend(csv.DictReader(f))
        with open(folder / "anomalies.csv", newline="") as f:
            anomaly_rows_all.extend(csv.DictReader(f))
    for array in final.values():
        array.flush()
    write_csv(sample_rows, SAMPLE_COLUMNS, out / "samples.csv")
    write_csv(anomaly_rows_all, ANOMALY_COLUMNS, out / "anomalies.csv")
    return sample_rows, anomaly_rows_all


def lock_folder(out):
    """Mark `out` as being rendered. Two runs writing the same folder at once would overwrite
    each other's shards, so a second run is refused while the lock file exists."""
    lock = Path(out) / "render.lock"
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        raise RuntimeError(f"{out} is being rendered by another run. If no run is active "
                           f"(e.g. it was killed), delete {lock} and start again") from None
    os.write(fd, str(os.getpid()).encode())
    os.close(fd)
    return lock


def render_dataset(scenes_path, config_path, out, workers=1):
    """Render (or continue rendering) every scene of scenes_path into the folder `out`."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    lock = lock_folder(out)         # before anything else touches the folder
    try:
        prepare_output(scenes_path, config_path, out)
        return _render_locked(out, workers)
    finally:
        lock.unlink()               # also after Ctrl+C or an error


def _render_locked(out, workers):
    cfg = load_config(out / "config.toml")
    scenes = read_scenes(out / "scenes.jsonl")
    shard_size = cfg["output"]["shard_size"]
    n_shards = (len(scenes) + shard_size - 1) // shard_size
    missing = [k for k in range(n_shards) if not shard_folder(out, k).exists()]
    print(f"{len(scenes)} samples in {n_shards} shards, {n_shards - len(missing)} already done")

    started = time.time()
    render_shards(out, scenes, cfg, missing, workers)
    sample_rows, anomaly_rows_all = join_shards(out, len(scenes), cfg)
    # is_normal / visible come back from the csv as text
    for row in sample_rows:
        row["is_normal"] = row["is_normal"] == "True"
    for row in anomaly_rows_all:
        row["visible"] = row["visible"] == "True"
    report = build_report(sample_rows, anomaly_rows_all, time.time() - started, workers,
                          shard_size)
    with open(out / "build_report.json", "w") as f:
        json.dump(report, f, indent=2)
    shutil.rmtree(out / "shards")      # only after the report: the dataset is complete
    write_report(out)
    print(f"report: {out / 'report' / 'REPORT.md'}")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--scenes", default="data/scenes.jsonl")
    parser.add_argument("--config", default="configs/v3.toml")
    parser.add_argument("--out", required=True,
                        help="folder for the dataset; run again with the same arguments to "
                             "continue an interrupted run")
    parser.add_argument("--workers", type=int, default=4, help="processes rendering in parallel")
    args = parser.parse_args()
    report = render_dataset(args.scenes, args.config, args.out, args.workers)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
