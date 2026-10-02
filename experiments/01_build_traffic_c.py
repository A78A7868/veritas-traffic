"""Sweep a scene across the Traffic-C grid and record how the count moves.

This produces the Phase 2 artefact: for one scene, the count under clean input
and under all 35 (corruption, severity) cells, plus the per-run telemetry the
Auditor will later consume.

On the training signal
----------------------
The obvious target for the Auditor is absolute counting error, which needs a
hand-counted label per clip. Hand-counting does not scale: on a congested
multi-lane clip the model-independent slit scan is unreadable, because
stop-and-go vehicles dwell on the line for seconds and smear across lanes
(outputs/ground_truth/urban_dense_slit_*.png). Ground truth is hardest to
obtain exactly where the system is least reliable.

So the sweep records **count drift** instead: ``count(corrupted) -
count(clean)``, for the same clip, the same pipeline, the same seed. Because
corruption preserves the true count, every unit of drift is a counting error
introduced by degradation, and it is known exactly without a single human label.

Drift is a proxy, not a substitute, and the paper must say so. If the clean run
already has error e0 and the corrupted run has error e_c, drift measures
e_c - e0, not e_c. It is the right target for *detecting* degradation, and a
small set of hand-counted scenes anchors the constant offset needed to turn it
into absolute error. The consequence is the useful part: the Auditor needs no
human labels to train, only to validate.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from veritas.config import RunConfig, SceneConfig
from veritas.corrupt import SEVERITIES, CorruptionSpec, grid
from veritas.export import write_table_csv
from veritas.pipeline import Pipeline

ROOT = Path(__file__).resolve().parents[1]


def run_cell(
    scene: SceneConfig,
    clip: Path,
    cfg: RunConfig,
    spec: CorruptionSpec | None,
    max_frames: int | None,
) -> dict:
    pipeline = Pipeline(scene, cfg, corruption=spec)
    for _ in pipeline.run(clip, max_frames=max_frames):
        pass
    summary = pipeline.summary
    counts = pipeline.counter.state
    return {
        "scene": scene.name,
        "camera_id": scene.camera_id,
        "corruption": spec.name if spec else "clean",
        "severity": spec.severity if spec else 0,
        "seed": spec.seed if spec else 0,
        "count_total": counts.total,
        **{f"count_{name}": n for name, n in sorted(counts.per_class.items())},
        "frames": summary.frames,
        "fps": round(summary.fps, 2),
        "mean_inference_ms": round(summary.mean_inference_ms, 2),
        "gated_away": summary.gated_away,
        "tracks_issued": max(pipeline.registry.records, default=0),
        "track_records": len(pipeline.registry.records),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", type=Path)
    parser.add_argument("--model", default="weights/yolo11n.pt")
    parser.add_argument("--tracker", default="bytetrack")
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--corruptions", nargs="*", default=None)
    parser.add_argument("--severities", nargs="*", type=int, default=list(SEVERITIES))
    parser.add_argument("--out", type=Path, default=ROOT / "experiments" / "artifacts")
    args = parser.parse_args()

    scene = SceneConfig.load(args.scene)
    clip = scene.resolve_clip(args.scene.parent)
    cfg = RunConfig(model=args.model, tracker=args.tracker)
    args.out.mkdir(parents=True, exist_ok=True)

    cells: list[CorruptionSpec | None] = [None]
    cells += grid(args.corruptions, tuple(args.severities), seed=args.seed)

    rows: list[dict] = []
    for i, spec in enumerate(cells, 1):
        label = spec.slug if spec else "clean"
        print(f"[{i}/{len(cells)}] {scene.name} {label}", flush=True)
        row = run_cell(scene, clip, cfg, spec, args.max_frames)
        rows.append(row)

    clean = next(r for r in rows if r["corruption"] == "clean")
    for row in rows:
        row["count_clean"] = clean["count_total"]
        row["drift"] = row["count_total"] - clean["count_total"]
        row["abs_drift"] = abs(row["drift"])
        if scene.ground_truth is not None:
            truth = scene.ground_truth.total
            row["truth_total"] = truth
            row["abs_error"] = abs(row["count_total"] - truth)

    stem = f"{scene.name}_traffic_c"
    write_table_csv(rows, args.out / f"{stem}.csv")
    (args.out / f"{stem}.json").write_text(json.dumps(rows, indent=2))
    print(f"\n{len(rows)} cells -> {(args.out / f'{stem}.csv').relative_to(ROOT)}")
    print(f"clean count = {clean['count_total']}")
    worst = max(rows, key=lambda r: r["abs_drift"])
    print(f"largest drift: {worst['corruption']} s{worst['severity']} -> {worst['drift']:+d}")


if __name__ == "__main__":
    main()
