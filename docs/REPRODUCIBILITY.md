# Reproducibility

Every number in the paper must be regenerable from a clean clone with these commands and nothing else.

## Environment

| | |
|---|---|
| Python | 3.13.7 (Homebrew, arm64) — `requires-python >=3.11` |
| hardware | Apple Silicon, MPS backend |
| torch | 2.14.1 |
| ultralytics | 8.4.171 |
| supervision | 0.30.6 |
| opencv-python | 5.0.0 |
| scikit-learn | 1.9.1 |

`lightgbm` was deliberately dropped: its wheel needs a system `libomp.dylib` that is absent on a stock macOS, so a reviewer cloning the repo hits a `dlopen` failure before running anything. `sklearn.ensemble.HistGradientBoostingRegressor` provides the same gradient-boosted regression with built-in quantile loss from a pure wheel. One fewer native dependency between a reader and a reproduction.

## Setup

```bash
python3.13 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,plot]"
python scripts/fetch_assets.py
```

`fetch_assets.py` is the **only** step that touches the network. It writes to `weights/` and `data/clips/`, both gitignored. Everything after it runs airgapped.

## Determinism

- Detection and tracking are deterministic given identical weights, input, device, and thresholds.
- Device matters: MPS and CPU can differ in the last decimal of confidence, which can flip a detection sitting exactly on the threshold. Record the device with every result — `summary.json` does this automatically.
- Corruption generation (Phase 2) is seeded per `(clip, corruption, severity)` so Traffic-C regenerates byte-identically.
- Auditor training (Phase 4) fixes `random_state` and uses **camera-level** holdout, never random splits — a random split leaks the same camera into train and test and inflates the headline result.

## Reproducing the Phase 1 baseline

```bash
pytest                                                   # 119 tests
veritas run --scene scenes/highway_sparse.yaml --model weights/yolo11n.pt
veritas run --scene scenes/urban_dense.yaml   --model weights/yolo11n.pt
```

Counts appear in `outputs/<scene>/summary.json`; `events.csv` holds one row per crossing, so every count is re-derivable and independently checkable.

## Reproducing Phases 2–4

```bash
# Phase 2: Traffic-C sweep (clip-level drift, 7 corruptions x 5 severities)
python experiments/01_build_traffic_c.py scenes/urban_dense.yaml

# Phase 3: per-window telemetry + drift labels
python experiments/02_harvest_telemetry.py scenes/urban_dense.yaml

# Phase 4: the Auditor, leave-one-corruption-out (one camera available)
python experiments/03_train_auditor.py experiments/artifacts/urban_dense_telemetry.csv \
    --group corruption --families tracking image both
```

Phase 4 numbers in RESULTS.md predate the line-proximity features; `--families
tracking image both` selects exactly the 17/7/24 columns used then.

## Cross-camera holdout (UA-DETRAC)

```bash
# needs KAGGLE_USERNAME / KAGGLE_KEY and network access to kaggle.com
python scripts/fetch_ua_detrac.py --sequences MVI_20011 MVI_20032 MVI_20035 MVI_20061

# check each line against the annotations before harvesting
veritas run --scene scenes/detrac_cam01.yaml --model weights/yolo11n.pt
python scripts/detrac_truth.py scenes/detrac_cam01.yaml data/annotations/MVI_20011.xml \
    --events outputs/detrac_cam01/clean/events.csv

# harvest with truth, then hold out whole cameras
python experiments/02_harvest_telemetry.py scenes/detrac_cam01.yaml \
    --truth-xml data/annotations/MVI_20011.xml --max-frames 900
python experiments/03_train_auditor.py experiments/artifacts/*_telemetry.csv \
    --group camera --target drift --save-model experiments/artifacts/auditor.joblib
```

`--target drift` trains the signed model (needed for fog, which over-counts);
`--target error` uses annotated truth and only works on harvests made with
`--truth-xml`. Every run reports 0.1–0.9 interval coverage on held-out groups.

## Recording results

`experiments/RESULTS.md` is append-only and every entry carries model, tracker, gate, hysteresis, device, and date. A number without its configuration is not a result.
