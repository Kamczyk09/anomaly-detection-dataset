"""scenes.jsonl: one scene (everything random about one sample) per line.

Drawing scenes is fast and is kept apart from rendering, so the distributions can be checked
before the slow part runs, and any single sample can be rendered again from its line.

Usage:
    python scenes.py --catalogue data/test.csv --n 1000 --seed 0 --out data/scenes.jsonl
    python scenes.py --normal --catalogue data/train.csv --out data/scenes_train.jsonl
"""
import argparse
import json
from collections import Counter
from pathlib import Path

from catalogue import load_catalogue
from pipeline import load_config, make_scene, sample_scene


def sample_scenes(n, captures, cfg, global_seed):
    """Scenes with sample_id 0 .. n-1."""
    return [sample_scene(sample_id, captures, cfg, global_seed) for sample_id in range(n)]


def normal_scenes(captures):
    """One scene without anomalies for every recording, to train or validate a model."""
    return [make_scene(i, None, capture, []) for i, capture in enumerate(captures)]


def write_scenes(scenes, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for scene in scenes:
            f.write(json.dumps(scene) + "\n")


def read_scenes(path):
    with open(path) as f:
        return [json.loads(line) for line in f]


def print_summary(scenes):
    """What was drawn: normal share, bands, classes."""
    normal = sum(len(scene["anomalies"]) == 0 for scene in scenes)
    print(f"{len(scenes)} scenes, {normal} normal ({normal / len(scenes):.0%})")
    print("bands:  ", dict(Counter(scene["band"] for scene in scenes)))
    kinds = Counter(a["type"] for scene in scenes for a in scene["anomalies"])
    print("classes:", dict(kinds))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="configs/v3.toml")
    parser.add_argument("--catalogue", default="data/test.csv")
    parser.add_argument("--n", type=int, help="number of samples")
    parser.add_argument("--normal", action="store_true",
                        help="every recording once, without anomalies, instead of --n random samples")
    parser.add_argument("--seed", type=int, default=0, help="global seed")
    parser.add_argument("--out", default="data/scenes.jsonl")
    args = parser.parse_args()

    if args.normal == (args.n is not None):
        parser.error("give either --n or --normal")

    captures = load_catalogue(args.catalogue)
    if args.normal:
        scenes = normal_scenes(captures)
    else:
        scenes = sample_scenes(args.n, captures, load_config(args.config), args.seed)
    write_scenes(scenes, args.out)
    print_summary(scenes)
    print(f"written to {args.out}")


if __name__ == "__main__":
    main()
