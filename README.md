# RF anomaly dataset generator

Makes a dataset for anomaly detection and segmentation in radio spectrograms. The backgrounds are
real recordings from [WASD](https://github.com/bk-squared/WASD) (raw IQ, about 21 ms each).
Synthetic anomalies (tones, chirps, chirp trains, pulses, combs, OFDM blocks, FSK) are added to the
IQ, and only then the spectrograms and all labels (masks, boxes) are computed, from the signals
themselves.

How it works and why: `.claude/DESIGN.md`. How the code is written: `.claude/CLAUDE.md`.

## Setup

Python 3.11+ with `numpy`, `scipy`, `matplotlib` (figures only) and `pytest` (tests only):

```bash
python -m venv .venv && .venv/bin/pip install numpy scipy matplotlib pytest
```

The WASD IQ files are expected as `<root>/<band>/bin/IQ_<timestamp>.bin`, with optional
`<root>/<band>/IQ_<timestamp>.json` metadata, as in the WASD release. They are only read.

## Making a dataset: three commands

```bash
# 1. Which recordings can be used as backgrounds -> data/catalogue.csv  (seconds)
.venv/bin/python catalogue.py --root "<folder with one folder per band>"

# 2. Draw everything random about every sample -> data/scenes.jsonl     (seconds)
.venv/bin/python scenes.py --n 1000 --seed 0

# 3. Render images, masks and tables, and a report -> data/dataset_v1  (about 1.4 s per image
#    and core; 0.5 GB of memory per worker)
.venv/bin/python render.py --scenes data/scenes.jsonl --out data/dataset_v1 --workers 4
```

If step 3 is interrupted, run the same command again: finished shards are kept. Step 2 prints how
many samples are normal and which bands and classes were drawn, so the settings can be checked
before step 3.

All settings (share of normal images, anomalies per image, classes, bands, power, line
thickness, ...) are in `configs/v1.toml`, with comments. `[power] isr_mode` chooses how anomaly power is measured;
see `.claude/DESIGN.md`, section 7.

## What a dataset contains

| file | content |
|---|---|
| `images.npy` | (n, 400, 400) spectrograms, power in dB; rows = time (21.1 ms), columns = frequency (±24 MHz) |
| `masks.npy` | (n, 400, 400) class id per pixel, 0 = background |
| `instances.npy` | (n, 400, 400) anomaly per pixel (`anomaly_index` + 1), 0 = background |
| `samples.csv` | one row per image; row i belongs to index i of every array |
| `anomalies.csv` | one row per inserted anomaly: class, ISR, visible, box, parameters |
| `report/REPORT.md` | statistics and figures: normal share, visible anomalies, anomalous pixels, classes, bands, ... |
| `scenes.jsonl`, `config.toml`, `build_report.json` | how the dataset was made; any sample can be rendered again |

Class ids: 1 tone, 2 chirp, 3 pulse, 4 comb, 5 ofdm, 6 fsk, 7 chirp_train.

```python
import csv, numpy as np
images = np.load("data/dataset_v1/images.npy", mmap_mode="r")
masks = np.load("data/dataset_v1/masks.npy", mmap_mode="r")
samples = list(csv.DictReader(open("data/dataset_v1/samples.csv")))
```

The generator makes no train/test split. Keep all images of one recording (`source_capture`) on
the same side; recordings close in time or from the same band can also look alike.

## Other tools

```bash
.venv/bin/python report.py --dataset data/dataset_v1    # write the report of a dataset again
.venv/bin/python calibrate.py --n 600 --workers 5       # at which ISR do anomalies become visible
.venv/bin/python -m pytest                              # tests, about 1.5 min, no real data needed
```

`try_data.ipynb` shows every step on one recording, the line thickness, a rendered dataset and the
results of the difficulty calibration.

## Files

| file | job |
|---|---|
| `catalogue.py` | list the recordings and whether each can be used |
| `scenes.py` | write and read `scenes.jsonl` |
| `render.py` | render scenes in parallel shards into a dataset folder |
| `report.py`, `report_figures.py` | statistics and figures of a dataset |
| `calibrate.py` | difficulty calibration |
| `pipeline.py` | drawing a scene (`sample_scene`) and rendering it (`render_scene`) |
| `anomalies.py` | the anomaly signals |
| `spectrogram.py` | IQ to a 400 x 400 power map |
| `labels.py` | masks and boxes |
| `configs/v1.toml` | all settings |
| `tests/` | `pytest` tests |
| `colab/` | Colab notebooks that copy the full WASD archive to your Google Drive and extract a sample of recordings |
