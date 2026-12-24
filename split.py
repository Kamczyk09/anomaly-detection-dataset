"""Split the recordings into training, validation and test backgrounds, by time within each band.

Recordings made seconds apart look almost the same, so a random split would leak. In every band the
first recordings go to training, the next to validation and the last to test. The recordings of
the last --gap-minutes before each border are left out.

Writes data/train.csv, data/val.csv and data/test.csv, in the format of the catalogue. Synthetic
test images are drawn from data/test.csv (scenes.py); models are trained on data/train.csv.

Usage:
    python split.py --catalogue data/catalogue.csv --val 0.1 --test 0.2 --gap-minutes 5
"""
import argparse
from datetime import datetime, timedelta
from pathlib import Path

from catalogue import load_catalogue, write_catalogue


def capture_time(row):
    return datetime.fromisoformat(row["capture_time"][:26])     # datetime keeps microseconds


def split_band(rows, val_share, test_share, gap):
    """Training, validation and test rows of one band."""
    rows = sorted(rows, key=capture_time)
    val_start = round(len(rows) * (1 - val_share - test_share))
    test_start = round(len(rows) * (1 - test_share))
    train, val, test = rows[:val_start], rows[val_start:test_start], rows[test_start:]
    train = [row for row in train if capture_time(row) < capture_time(val[0]) - gap]
    val = [row for row in val if capture_time(row) < capture_time(test[0]) - gap]
    return train, val, test


def split_catalogue(rows, val_share, test_share, gap):
    """{"train": rows, "val": rows, "test": rows} over all bands."""
    parts = {"train": [], "val": [], "test": []}
    for band in sorted({row["band"] for row in rows}):
        in_band = [row for row in rows if row["band"] == band]
        for name, part in zip(parts, split_band(in_band, val_share, test_share, gap)):
            parts[name].extend(part)
    return parts


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--catalogue", default="data/catalogue.csv")
    parser.add_argument("--val", type=float, default=0.1, help="share of recordings")
    parser.add_argument("--test", type=float, default=0.2, help="share of recordings")
    parser.add_argument("--gap-minutes", type=float, default=5)
    parser.add_argument("--out", default="data", help="folder for train.csv, val.csv, test.csv")
    args = parser.parse_args()

    parts = split_catalogue(load_catalogue(args.catalogue), args.val, args.test,
                            timedelta(minutes=args.gap_minutes))
    print(f"{'band':12s}" + "".join(f"{name:>8s}" for name in parts))
    for band in sorted({row["band"] for row in parts["train"]}):
        counts = [sum(row["band"] == band for row in part) for part in parts.values()]
        print(f"{band:12s}" + "".join(f"{count:8d}" for count in counts))
    print(f"{'all':12s}" + "".join(f"{len(part):8d}" for part in parts.values()))
    for name, part in parts.items():
        write_catalogue(part, Path(args.out) / f"{name}.csv")


if __name__ == "__main__":
    main()
