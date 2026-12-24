"""Catalogue of IQ captures: one row per .bin file, saying whether it can be used as a background.

The files are only looked at, never opened for writing. Expected layout (as in the WASD release):

    <root>/<band>/bin/IQ_<timestamp>.bin
    <root>/<band>/IQ_<timestamp>.json      metadata, optional

Usage:
    python catalogue.py --root <folder with band folders> --config configs/v3.toml --out data/catalogue.csv
"""
import argparse
import csv
import json
from datetime import datetime
from pathlib import Path

from pipeline import load_config

COLUMNS = ["source_capture", "path", "band", "capture_time", "num_samples", "sample_rate_hz",
           "center_freq_hz", "level_offset_db", "has_metadata", "included", "exclude_reason"]

BYTES_PER_SAMPLE = 8      # one complex sample = int32 I + int32 Q
KNOWN_IQ_DATAFORM = 2     # the only value we checked against the data: interleaved int32


def parse_capture_time(name):
    """Capture time from a name like IQ_2024-04-19T17-22-10_111471224, or '' if it does not fit."""
    parts = name.split("_")
    if len(parts) != 3:
        return ""
    try:
        second = datetime.strptime(parts[1], "%Y-%m-%dT%H-%M-%S")
    except ValueError:
        return ""
    return f"{second.isoformat()}.{parts[2].zfill(9)}"   # nanoseconds kept as text


def read_metadata(bin_path):
    """The .json next to the bin folder, or None if there is none."""
    json_path = bin_path.parent.parent / (bin_path.stem + ".json")
    if not json_path.exists():
        return None
    with open(json_path) as f:
        return json.load(f)


def exclude_reason(num_samples, metadata, cfg):
    """Why a capture cannot be used, or '' if it can."""
    if num_samples < cfg["capture"]["num_samples"]:
        return f"too short: {num_samples} samples"
    if metadata is None:
        return ""       # no metadata to contradict the config; the format is assumed
    if metadata["iq_dataform"] != KNOWN_IQ_DATAFORM:
        return f"unknown sample format: iq_dataform = {metadata['iq_dataform']}"
    if metadata["sampling_frequency"] != cfg["capture"]["sample_rate_hz"]:
        return f"sample rate {metadata['sampling_frequency']} Hz"
    return ""


def describe_capture(bin_path, cfg):
    """One catalogue row for one .bin file."""
    metadata = read_metadata(bin_path)
    num_samples = bin_path.stat().st_size // BYTES_PER_SAMPLE
    reason = exclude_reason(num_samples, metadata, cfg)
    return {"source_capture": bin_path.name,
            "path": str(bin_path.resolve()),
            "band": bin_path.parent.parent.name,
            "capture_time": parse_capture_time(bin_path.stem),
            "num_samples": num_samples,
            "sample_rate_hz": "" if metadata is None else metadata["sampling_frequency"],
            "center_freq_hz": "" if metadata is None else metadata["frequency"],
            "level_offset_db": "" if metadata is None else metadata.get("iq_level_offset", ""),
            "has_metadata": metadata is not None,
            "included": reason == "",
            "exclude_reason": reason}


def build_catalogue(root, cfg):
    """Rows for every <root>/<band>/bin/*.bin, sorted by band and name."""
    paths = sorted(Path(root).glob("*/bin/*.bin"))
    return [describe_capture(path, cfg) for path in paths]


def write_catalogue(rows, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def load_catalogue(path):
    """The usable captures of a catalogue: list of dicts with path and band."""
    with open(path, newline="") as f:
        return [row for row in csv.DictReader(f) if row["included"] == "True"]


def print_summary(rows):
    """Captures per band: usable, excluded, and how many have no metadata."""
    bands = sorted({row["band"] for row in rows})
    print(f"{'band':12s} {'usable':>7s} {'excluded':>9s} {'no metadata':>12s}")
    for band in bands:
        in_band = [row for row in rows if row["band"] == band]
        usable = sum(row["included"] for row in in_band)
        missing = sum(not row["has_metadata"] for row in in_band)
        print(f"{band:12s} {usable:7d} {len(in_band) - usable:9d} {missing:12d}")
    reasons = sorted({row["exclude_reason"] for row in rows if row["exclude_reason"]})
    for reason in reasons:
        count = sum(row["exclude_reason"] == reason for row in rows)
        print(f"excluded ({count}): {reason}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", required=True, help="folder containing one folder per band")
    parser.add_argument("--config", default="configs/v3.toml")
    parser.add_argument("--out", default="data/catalogue.csv")
    args = parser.parse_args()

    rows = build_catalogue(args.root, load_config(args.config))
    if not rows:
        raise SystemExit(f"no files matching {args.root}/<band>/bin/*.bin")
    write_catalogue(rows, args.out)
    print_summary(rows)
    print(f"written {len(rows)} rows to {args.out}")


if __name__ == "__main__":
    main()
