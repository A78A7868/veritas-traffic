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

Targets
-------
`--target abs_drift` (default) is the Phase 4 setting. `--target drift` trains
a signed model, which can say whether the count is high or low -- needed for
fog, which over-counts. `--target error` uses count minus annotated truth, and
exists only for scenes harvested with `--truth` (UA-DETRAC). Signed runs are
scored on magnitude, with sign agreement reported alongside, so the two are
directly comparable.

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

from veritas.auditor import (
    FAMILIES,
    Auditor,
    interval_coverage,
    leave_one_group_out,
    risk_coverage,
    select_features,
)

ROOT = Path(__file__).resolve().parents[1]


def load(paths: list[Path]) -> list[dict]:
    rows: list[dict] = []
    for path in paths:
        rows += list(csv.DictReader(open(path)))
    return rows


def matrix(rows: list[dict], features: list[str]) -> np.ndarray:
    return np.array([[float(r[f]) for f in features] for r in rows], dtype=float)


def report(name: str, y: np.ndarray, pred: np.ndarray, signed: bool = False) -> dict:
    """Magnitude ranking and error. Signed runs also report direction agreement."""
    valid = ~np.isnan(pred)
    y, pred = y[valid], pred[valid]
    mag_y, mag_p = np.abs(y), np.abs(pred)
    rho, p = spearmanr(mag_p, mag_y) if y.size > 2 else (float("nan"), float("nan"))
    mae = float(np.mean(np.abs(pred - y)))
    out = {"name": name, "spearman": float(rho), "p_value": float(p), "mae": mae, "n": int(y.size)}
    extra = ""
    if signed:
        big = mag_y >= 2
        if big.any():
            agree = float((np.sign(pred[big]) == np.sign(y[big])).mean())
            out["sign_agreement"] = agree
            extra = f"  sign={agree:.2f} (|y|>=2, n={int(big.sum())})"
    print(f"  {name:<34} rho={rho:+.3f} (p={p:.1e})  MAE={mae:.2f}  n={y.size}{extra}")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("telemetry", nargs="+", type=Path)
    parser.add_argument("--group", choices=["camera", "corruption"], default="camera")
    parser.add_argument("--target", choices=["abs_drift", "drift", "error"], default="abs_drift")
    parser.add_argument(
        "--families", nargs="*", default=None,
        help=f"Feature families to compare (default: all present). Known: {sorted(FAMILIES)}",
    )
    parser.add_argument(
        "--save-model", type=Path, default=None,
        help="Also fit one Auditor on every window and save it, for `veritas run --auditor`.",
    )
    parser.add_argument("--save-family", default="tracking")
    parser.add_argument("--out", type=Path, default=ROOT / "experiments" / "artifacts")
    args = parser.parse_args()

    rows = load(args.telemetry)
    if args.target not in rows[0]:
        raise SystemExit(f"column {args.target!r} missing; harvest with --truth for 'error'")
    signed = args.target != "abs_drift"
    y = np.array([float(r[args.target]) for r in rows])
    if not signed:
        y = np.abs(y)
    key = "camera_id" if args.group == "camera" else "corruption"
    groups = np.array([r[key] for r in rows])
    unique = sorted(set(groups))
    print(f"{len(rows)} windows  |  grouping by {args.group}: {len(unique)} groups")
    print(
        f"target {args.target}: mean |y| {np.abs(y).mean():.2f}  max |y| {np.abs(y).max():.0f}  "
        f"nonzero {(y != 0).sum()}  over-counts {(y > 0).sum()}  under-counts {(y < 0).sum()}"
    )
    present = set(rows[0])
    families = args.families or [
        f for f in FAMILIES if set(select_features(f)).issubset(present)
    ]
    missing = [f for f in families if not set(select_features(f)).issubset(present)]
    if missing:
        raise SystemExit(f"families {missing} need columns this harvest lacks; re-harvest")

    if len(unique) < 2:
        raise SystemExit(
            f"only {len(unique)} {args.group} group(s) present: {unique}. "
            "Leave-one-group-out needs at least 2. Harvest more before reporting."
        )

    results = {
        "grouping": args.group,
        "groups": unique,
        "n": len(rows),
        "target": args.target,
        "families": {},
    }

    print("\n=== leave-one-group-out, by feature family ===")
    for family in families:
        features = select_features(family)
        X = matrix(rows, features)
        out = leave_one_group_out(X, y, groups, family=family, signed=signed)
        pred = out["predictions"]
        entry = report(f"{family} ({len(features)} features)", y, pred, signed)
        entry["interval_coverage"] = interval_coverage(y, out["lower"], out["upper"])
        print(f"  {'':<34} 0.1-0.9 interval coverage {entry['interval_coverage']:.2f}")
        entry["risk_coverage"] = [
            list(map(float, a)) for a in risk_coverage(y, np.nan_to_num(pred))
        ]
        results["families"][family] = entry

    print("\n=== baseline: best single feature, used univariately ===")
    best = None
    for feature in select_features("all"):
        if feature not in present:
            continue
        column = np.array([float(r[feature]) for r in rows])
        if column.std() == 0:
            continue
        rho, _ = spearmanr(column, np.abs(y))
        if best is None or abs(rho) > abs(best[1]):
            best = (feature, rho)
    if best:
        print(f"  {best[0]:<34} rho={best[1]:+.3f}")
        results["best_single_feature"] = {"feature": best[0], "spearman": float(best[1])}

    best_family = max(families, key=lambda f: results["families"][f]["spearman"])
    print(f"\n=== per-group breakdown ({best_family}, the best family above) ===")
    X = matrix(rows, select_features(best_family))
    pred = leave_one_group_out(X, y, groups, family=best_family, signed=signed)["predictions"]
    per_group = {}
    for group in unique:
        mask = groups == group
        if mask.sum() < 3:
            continue
        rho, _ = spearmanr(np.abs(pred[mask]), np.abs(y[mask]))
        mae = float(np.mean(np.abs(pred[mask] - y[mask])))
        per_group[group] = {"spearman": float(rho), "mae": mae, "n": int(mask.sum())}
        print(f"  held out {group:<22} rho={rho:+.3f}  MAE={mae:.2f}  n={int(mask.sum())}")
    results["per_group"] = per_group
    results["per_group_family"] = best_family

    if args.save_model:
        features = select_features(args.save_family)
        model = Auditor(family=args.save_family, signed=signed).fit(matrix(rows, features), y)
        model.save(args.save_model)
        results["saved_model"] = str(args.save_model)
        print(f"\nsaved {args.save_family} Auditor (fit on all {len(rows)} windows) -> "
              f"{args.save_model}")

    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / f"auditor_{args.group}_{args.target}.json"
    path.write_text(json.dumps(results, indent=2))
    print(f"\n-> {path}")


if __name__ == "__main__":
    main()
