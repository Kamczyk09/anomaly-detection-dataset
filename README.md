# RF anomaly dataset generator

Makes a dataset for anomaly detection and segmentation in radio spectrograms. The backgrounds are
real LTE and 5G recordings from [WASD](#the-wasd-dataset) (raw IQ, about 21 ms each).
Synthetic anomalies (tones, chirps, chirp trains, pulses, combs, OFDM blocks, FSK) are added to the
IQ, and only then the spectrograms and all labels (masks, boxes) are computed, from the signals
themselves.

![A real recording, the same recording with synthetic anomalies, and the label mask](images/overview.png)

The spectrograms have the exact format of the published WASD images, and the default settings follow
the statistics of the WASD anomalies. A model can therefore be trained on normal images made here and
tested both on WASD and on the synthetic images.

## Setup

Python 3.11+ with `numpy`, `scipy`, `matplotlib` (figures only) and `pytest` (tests only):

```bash
python -m venv .venv && .venv/bin/pip install numpy scipy matplotlib pytest
```

The IQ recordings of WASD are needed (see [below](#the-wasd-dataset)), in the folders of its release:
`<root>/<band>/bin/IQ_<timestamp>.bin`, with optional `<root>/<band>/IQ_<timestamp>.json` metadata.
They are only read.

## Making a dataset: four commands

```bash
# 1. Which recordings can be used as backgrounds -> data/catalogue.csv  (seconds)
.venv/bin/python catalogue.py --root "<folder with one folder per band>"

# 2. Split them by time: data/train.csv (70%, normal images for training), val.csv, test.csv
.venv/bin/python split.py

# 3. Draw everything random about every sample -> data/scenes.jsonl     (seconds)
#    Backgrounds come from data/test.csv
.venv/bin/python scenes.py --n 1000 --seed 0

# 4. Render images, masks and tables, and a report -> data/dataset_v3  (about 1 s per image
#    and core; 0.5 GB of memory per worker)
.venv/bin/python render.py --scenes data/scenes.jsonl --out data/dataset_v3 --workers 4
```

If step 4 is interrupted, run the same command again: finished shards are kept. Step 3 prints how
many samples are normal and which bands and classes were drawn, so the settings can be checked
before step 4.

The full test set has the layout of the WASD segmentation dataset: 11 ISR levels of 4,750 images, the
same backgrounds at every level with new anomalies (`[test_set]` in the config). Image
`level * 4750 + row`; `isr_level_db` in `samples.csv`:

```bash
.venv/bin/python scenes.py --test-set --seed 1 --out data/scenes_synthetic_test.jsonl
.venv/bin/python render.py --scenes data/scenes_synthetic_test.jsonl --out data/synthetic_test --workers 6
```

Normal images for training and validation, every recording once and without anomalies:

```bash
.venv/bin/python scenes.py --normal --catalogue data/train.csv --out data/scenes_train.jsonl
.venv/bin/python render.py --scenes data/scenes_train.jsonl --out data/normal_train --workers 6
```

All settings (share of normal images, anomalies per image, classes, bands, power, line
thickness, ...) are in `configs/v3.toml` (the default), with comments.

The power of an anomaly is given as ISR (interference-to-signal ratio) in dB. `[power] isr_mode`
chooses what it is compared with:

- `band` (default): a fixed level for each frequency band, measured from the WASD images;
- `global`: the average power of the recording;
- `local`: the background power in the pixels where the anomaly is.

## What a dataset contains

| file | content |
|---|---|
| `images.npy` | (n, 400, 400) spectrograms in the exact format of the WASD images (uint16, value / 336.08 = dB); rows = time (21.1 ms), columns = frequency (±24 MHz) |
| `masks.npy` | (n, 400, 400) class id per pixel, 0 = background |
| `instances.npy` | (n, 400, 400) anomaly per pixel (`anomaly_index` + 1), 0 = background |
| `samples.csv` | one row per image; row i belongs to index i of every array |
| `anomalies.csv` | one row per inserted anomaly: class, ISR, visible, box, parameters |
| `report/REPORT.md` | statistics and figures: normal share, visible anomalies, anomalous pixels, classes, bands, ... |
| `scenes.jsonl`, `config.toml`, `build_report.json` | how the dataset was made; any sample can be rendered again |

Class ids: 1 tone, 2 chirp, 3 pulse, 4 comb, 5 ofdm, 6 fsk, 7 chirp_train.

```python
import csv, numpy as np
images = np.load("data/dataset_v3/images.npy", mmap_mode="r")
masks = np.load("data/dataset_v3/masks.npy", mmap_mode="r")
samples = list(csv.DictReader(open("data/dataset_v3/samples.csv")))
```

Train on recordings from `data/train.csv` only. If you split a dataset further, keep all images of
one recording (`source_capture`) on the same side; recordings close in time also look alike.

## Other tools

```bash
.venv/bin/python report.py --dataset data/dataset_v3    # write the report of a dataset again
.venv/bin/python calibrate.py --n 600 --workers 5       # at which ISR do anomalies become visible
.venv/bin/python -m pytest                              # tests, about 1.5 min, no real data needed
```

`try_data.ipynb` shows every step on one recording, the line thickness, a rendered dataset and the
results of the difficulty calibration.

## Files

| file | job |
|---|---|
| `catalogue.py` | list the recordings and whether each can be used |
| `split.py` | split the recordings by time into training, validation and test |
| `scenes.py` | write and read `scenes.jsonl` |
| `render.py` | render scenes in parallel shards into a dataset folder |
| `report.py`, `report_figures.py` | statistics and figures of a dataset |
| `calibrate.py` | difficulty calibration |
| `pipeline.py` | drawing a scene (`sample_scene`) and rendering it (`render_scene`) |
| `anomalies.py` | the anomaly signals |
| `spectrogram.py` | IQ to a 400 x 400 power map |
| `labels.py` | masks and boxes |
| `configs/v1.toml` | the original settings, with all 7 classes; use with `--config` |
| `configs/v2.toml` | matched to the published WASD anomalies, power as global ISR (-29 to -9 dB); use with `--config` |
| `configs/v3.toml` | **default**: as v2, but power by the WASD rule: a fixed level per band, ISR -10 to 10 dB |
| `tests/` | `pytest` tests |
| `try_data.ipynb`, `spectrum_and_spectrogram.ipynb` | notebooks for looking at the data |

## The WASD dataset

The recordings come from WASD (Wireless Anomaly Signal Dataset): measurements over 19 LTE and 5G
bands, published with synthetic tones, chirps and pulses.

- Repository, with download links: <https://github.com/bk-squared/WASD>
- Paper: J. Kim, H. Kim, B. Kim, "Wireless Anomaly Signal Dataset (WASD): An Open Dataset for Wireless
  Cellular Spectrum Monitoring and Anomaly Detection", IEEE Access, 2024,
  [doi:10.1109/ACCESS.2024.3521946](https://doi.org/10.1109/ACCESS.2024.3521946)
- IEEE DataPort: <https://ieee-dataport.org/open-access/wasd-wireless-anomaly-signal-dataset>
