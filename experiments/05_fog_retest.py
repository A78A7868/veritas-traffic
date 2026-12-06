"""M3 fog re-test: does the line family + signed model fix the fog blind spot?

Phase 4 found fog was the one corruption the Auditor could not transfer to
(held-out rho +0.119 on urban_dense / overpass_b), because fog is the only
degradation that drives *over*-counting. M3 added line-proximity features and a
signed drift target to catch it. This scores every combination on the held-out
fog fold of a leave-one-corruption-out split, so "before" and "after" are fit
and evaluated on the same harvest and differ only in family and target.

Metrics, all on the fog windows only (never seen in training):
  rho       Spearman of |predicted| against |true drift|
  MAE       mean |predicted - true| on the model's own target scale
  sign      direction agreement where |drift| >= 2 (an unsigned model always
            says "+", so its sign score is just the over-count share)
  coverage  fraction of true values inside the 0.1-0.9 interval
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from veritas.auditor import interval_coverage, leave_one_group_out, select_features

ROOT = Path(__file__).resolve().parents[1]

CONFIGS = [
    ("tracking", "abs_drift"),  # the Phase 4 Auditor: the "before"
    ("tracking_line", "abs_drift"),  # line features alone, no sign
    ("tracking", "drift"),  # sign alone, no line features
    ("line", "drift"),
    ("tracking_line", "drift"),  # the M3 fix: both
    ("all", "drift"),
]


def fog_metrics(y, pred, lower, upper, mask, signed):
    y, p, lo, hi = y[mask], pred[mask], lower[mask], upper[mask]
    rho, pval = spearmanr(np.abs(p), np.abs(y))
    big = np.abs(y) >= 2
    sign_pred = np.sign(p) if signed else np.ones_like(p)
    return {
        "rho": float(rho),
        "p_value": float(pval),
        "mae": float(np.mean(np.abs(p - y))),
        "sign_accuracy": float((sign_pred[big] == np.sign(y[big])).mean()) if big.any() else None,
        "sign_n": int(big.sum()),
        "interval_coverage": float(interval_coverage(y, lo, hi)),
        "n": int(mask.sum()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("telemetry", type=Path)
    parser.add_argument("--out", type=Path, default=ROOT / "experiments" / "artifacts")
    args = parser.parse_args()

    rows = list(csv.DictReader(open(args.telemetry)))
    groups = np.array([r["corruption"] for r in rows])
    drift = np.array([float(r["drift"]) for r in rows])
    fog = groups == "fog"
    print(
        f"{len(rows)} windows; fog {fog.sum()}: over-counts {(drift[fog] > 0).sum()}, "
        f"under-counts {(drift[fog] < 0).sum()}, sum {drift[fog].sum():+.0f}"
    )

    results = {"telemetry": str(args.telemetry), "n": len(rows), "configs": []}
    print(f"\n{'family':<15}{'target':<11}{'rho':>8}{'MAE':>7}{'sign':>7}{'cover':>7}")
    for family, target in CONFIGS:
        signed = target == "drift"
        y = drift if signed else np.abs(drift)
        X = np.array([[float(r[f]) for f in select_features(family)] for r in rows])
        out = leave_one_group_out(X, y, groups, family=family, signed=signed)
        m = fog_metrics(y, out["predictions"], out["lower"], out["upper"], fog, signed)
        m.update(family=family, target=target)
        # Over-count windows specifically: does the model see them coming?
        over = fog & (drift > 0)
        if over.any():
            m["mean_pred_on_overcounts"] = float(out["predictions"][over].mean())
            m["mean_true_on_overcounts"] = float(drift[over].mean())
        results["configs"].append(m)
        sign = f"{m['sign_accuracy']:.2f}" if m["sign_accuracy"] is not None else "  -"
        print(
            f"{family:<15}{target:<11}{m['rho']:+8.3f}{m['mae']:7.2f}{sign:>7}"
            f"{m['interval_coverage']:7.2f}"
        )

    # Control: fog *seen* in training. Hold out one severity across every
    # corruption, so the fog s4 fold trains on fog s1-3 and s5. This asks whether
    # the features can describe the over-count at all, as opposed to anticipate it.
    severity = np.array([r["severity"] for r in rows])
    seen = fog & (severity != "0")
    results["fog_seen_control"] = []
    print("\ncontrol, leave-one-severity-out (fog seen in training), signed drift:")
    for family in ("tracking", "line", "tracking_line"):
        X = np.array([[float(r[f]) for f in select_features(family)] for r in rows])
        out = leave_one_group_out(X, drift, severity, family=family, signed=True)
        m = fog_metrics(drift, out["predictions"], out["lower"], out["upper"], seen, True)
        m.update(family=family, target="drift")
        results["fog_seen_control"].append(m)
        print(
            f"{family:<15}{'drift':<11}{m['rho']:+8.3f}{m['mae']:7.2f}"
            f"{m['sign_accuracy']:7.2f}{m['interval_coverage']:7.2f}"
        )

    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / "m3_fog_retest.json"
    path.write_text(json.dumps(results, indent=2))
    print(f"\n-> {path}")


if __name__ == "__main__":
    main()
