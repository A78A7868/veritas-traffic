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
pytest                                                   # 22 tests
veritas run --scene scenes/highway_sparse.yaml --model weights/yolo11n.pt
veritas run --scene scenes/urban_dense.yaml   --model weights/yolo11n.pt
```

Counts appear in `outputs/<scene>/summary.json`; `events.csv` holds one row per crossing, so every count is re-derivable and independently checkable.

## Recording results

`experiments/RESULTS.md` is append-only and every entry carries model, tracker, gate, hysteresis, device, and date. A number without its configuration is not a result.
