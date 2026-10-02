"""Train and evaluate the Auditor under a held-out split.

Grouping modes
--------------
`--group camera` is the headline evaluation: hold out a whole camera, so the
score measures transfer to an unseen viewpoint. It is what
docs/REPRODUCIBILITY.md commits to, and it requires at least two cameras with
real drift dynamic range.

`--group corruption` holds out whole corruption *types* instead: train on fog,
rain, blur and noise, then predict error under a degradation never seen in
training. This answers a different and also deployable question -- does the
Auditor generalise to a failure mode nobody anticipated? -- and it is honest to
report under its own name rather than as a stand-in for camera transfer.

Both are leave-one-group-out. There is no random-split mode, deliberately: a
random split over windows of one clip puts near-identical neighbouring windows
on both sides and measures interpolation, not generalisation.

Baselines
---------
Every run reports the Phase 2 floor alongside the model: the best single
telemetry feature, used univariately. An Auditor that does not beat one
hand-picked column is not earning its complexity, and that comparison belongs in
the output rather than in a footnote.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from veritas.auditor import leave_one_group_out, risk_coverage, select_features

ROOT = Path(__file__).resolve().parents[1]


def load(paths: list[Path]) -> list[dict]:
    rows: list[dict] = []
    for path in paths:
        rows += list(csv.DictReader(open(path)))
    return rows


def matrix(rows: list[dict], features: list[str]) -> np.ndarray:
    return np.array([[float(r[f]) for f in features] for r in rows], dtype=float)


def report(name: str, y: np.ndarray, pred: np.ndarray) -> dict:
    valid = ~np.isnan(pred)
    y, pred = y[valid], pred[valid]
    rho, p = spearmanr(pred, y) if y.size > 2 else (float("nan"), float("nan"))
    mae = float(np.mean(np.abs(pred - y)))
    print(f"  {name:<34} rho={rho:+.3f} (p={p:.1e})  MAE={mae:.2f}  n={y.size}")
    return {"name": name, "spearman": float(rho), "p_value": float(p), "mae": mae, "n": int(y.size)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("telemetry", nargs="+", type=Path)
    parser.add_argument("--group", choices=["camera", "corruption"], default="camera")
    parser.add_argument("--target", default="abs_drift")
    parser.add_argument("--out", type=Path, default=ROOT / "experiments" / "artifacts")
    args = parser.parse_args()

    rows = load(args.telemetry)
    y = np.array([abs(float(r[args.target])) for r in rows])
    key = "camera_id" if args.group == "camera" else "corruption"
    groups = np.array([r[key] for r in rows])
    unique = sorted(set(groups))
    print(f"{len(rows)} windows  |  grouping by {args.group}: {len(unique)} groups")
    print(
        f"target |{args.target}|: mean {y.mean():.2f}  max {y.max():.0f}  "
        f"nonzero {(y > 0).sum()}"
    )

    if len(unique) < 2:
        raise SystemExit(
            f"only {len(unique)} {args.group} group(s) present: {unique}. "
            "Leave-one-group-out needs at least 2. Harvest more before reporting."
        )

    results = {"grouping": args.group, "groups": unique, "n": len(rows), "families": {}}

    print("\n=== leave-one-group-out, by feature family ===")
    for family in ("tracking", "image", "both"):
        features = select_features(family)
        X = matrix(rows, features)
        pred = leave_one_group_out(X, y, groups, family=family)["predictions"]
        results["families"][family] = report(f"{family} ({len(features)} features)", y, pred)
        if family == "both":
            results["risk_coverage"] = [
                list(map(float, a)) for a in risk_coverage(y, np.nan_to_num(pred))
            ]

    print("\n=== baseline: best single feature, used univariately ===")
    best = None
    for feature in select_features("both"):
        column = np.array([float(r[feature]) for r in rows])
        if column.std() == 0:
            continue
        rho, _ = spearmanr(column, y)
        if best is None or abs(rho) > abs(best[1]):
            best = (feature, rho)
    if best:
        print(f"  {best[0]:<34} rho={best[1]:+.3f}")
        results["best_single_feature"] = {"feature": best[0], "spearman": float(best[1])}

    print("\n=== per-group breakdown (combined features) ===")
    X = matrix(rows, select_features("both"))
    pred = leave_one_group_out(X, y, groups)["predictions"]
    per_group = {}
    for group in unique:
        mask = groups == group
        if mask.sum() < 3:
            continue
        rho, _ = spearmanr(pred[mask], y[mask])
        mae = float(np.mean(np.abs(pred[mask] - y[mask])))
        per_group[group] = {"spearman": float(rho), "mae": mae, "n": int(mask.sum())}
        print(f"  held out {group:<22} rho={rho:+.3f}  MAE={mae:.2f}  n={int(mask.sum())}")
    results["per_group"] = per_group

    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / f"auditor_{args.group}.json"
    path.write_text(json.dumps(results, indent=2))
    print(f"\n-> {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
