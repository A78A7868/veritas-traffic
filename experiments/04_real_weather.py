"""Real-weather test: train the Auditor on synthetic corruptions, test on real rain.

Every Auditor number before this one is scored against a *synthetic* degradation:
Traffic-C corruptions applied to clean footage. That leaves the obvious question
open -- does an Auditor that learned from simulated rain recognise real rain?

This trains on the sunny UA-DETRAC cameras (every Traffic-C cell, so the model
sees synthetic rain, blur, fog and the rest) and tests on the clean, uncorrupted
windows of sequences filmed in real rain. The target is the annotated counting
error, `count - count_true`, so no harvest of the test set is corrupted and no
drift is involved: it is the deployed question, "is this window's count wrong,
and by how much?"

    python experiments/04_real_weather.py \\
        --train experiments/artifacts/detrac_cam0*_telemetry.csv \\
        --test experiments/artifacts/detrac_rain_*_telemetry.csv
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from veritas.auditor import FAMILIES, Auditor, interval_coverage, select_features


def load(paths: list[Path]) -> list[dict]:
    rows: list[dict] = []
    for path in paths:
        with path.open() as fh:
            rows.extend(csv.DictReader(fh))
    return rows


def matrix(rows: list[dict], features: list[str]) -> np.ndarray:
    return np.array([[float(r[f]) for f in features] for r in rows], dtype=float)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--train", nargs="+", type=Path, required=True)
    parser.add_argument("--test", nargs="+", type=Path, required=True)
    parser.add_argument("--families", nargs="*", default=None)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    train, test = load(args.train), load(args.test)
    for name, rows in (("train", train), ("test", test)):
        if not rows or "error" not in rows[0]:
            raise SystemExit(f"{name} rows need an `error` column: harvest with --truth-xml")
    y_train = np.array([float(r["error"]) for r in train])
    y_test = np.array([float(r["error"]) for r in test])
    count = np.array([float(r["count"]) for r in test])
    truth = np.array([float(r["count_true"]) for r in test])

    print(f"train {len(train)} windows from {sorted({r['camera_id'] for r in train})}")
    print(f"test  {len(test)} windows from {sorted({r['scene'] for r in test})}")
    print(f"test truth {truth.sum():.0f} crossings, counter {count.sum():.0f} "
          f"(accuracy {1 - abs(count.sum() - truth.sum()) / truth.sum():.3f}); "
          f"error mean {y_test.mean():+.2f}, train error mean {y_train.mean():+.2f}")

    families = args.families or [
        f for f in FAMILIES if all(c in test[0] for c in select_features(f))
    ]
    results = {}
    print("\n=== trained on synthetic corruptions, tested on real rain ===")
    for family in families:
        features = select_features(family)
        model = Auditor(family=family, signed=True).fit(matrix(train, features), y_train)
        point, lower, upper = model.predict_interval(matrix(test, features))
        rho, p = spearmanr(point, y_test)
        mae = float(np.mean(np.abs(point - y_test)))
        cov = interval_coverage(y_test, lower, upper)
        corrected = count - point
        corr_acc = 1 - abs(corrected.sum() - truth.sum()) / truth.sum()
        results[family] = {
            "rho": float(rho), "p": float(p), "mae": mae, "coverage": cov,
            "mean_predicted_error": float(point.mean()), "corrected_accuracy": float(corr_acc),
        }
        print(f"  {family:<14} rho={rho:+.3f} (p={p:.1e})  MAE={mae:.2f}  "
              f"coverage={cov:.2f}  mean predicted {point.mean():+.2f}  "
              f"count corrected by prediction: accuracy {corr_acc:.3f}")

    zero_mae = float(np.mean(np.abs(y_test)))
    print(f"\n  baseline: predict 0 error         MAE={zero_mae:.2f}")
    results["baseline_zero_mae"] = zero_mae

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(results, indent=2))
        print(f"\n-> {args.out}")


if __name__ == "__main__":
    main()
