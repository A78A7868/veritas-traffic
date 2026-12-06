"""Harvest the Auditor's training matrix: telemetry per window, drift per window.

Phase 2 produced one drift number per clip -- 35 labelled examples per scene,
which is too few to fit anything. This produces one labelled example per
*window*, so the same compute yields an order of magnitude more supervision at
the granularity the Auditor actually operates on: a deployed system reports a
count for the last N seconds, not for a whole clip.

Windows are frame-aligned, so window k covers the same frames in every
corruption of a clip. That is what makes the label well defined:

    drift(cell, k) = count(cell, window k) - count(clean, window k)

Still no human labels anywhere. Corruption cannot change how many vehicles
crossed during those frames, so every unit of drift is counting error the
degradation introduced.

With `--truth-xml` (UA-DETRAC scenes), each row also carries the annotated
true crossings for its window, `count_true`, and the absolute counting error
`error = count - count_true`. That is what turns drift into accuracy.

Nothing derived from the count enters the feature vector. Predicting count error
from the count would be circular, and Phase 2 already showed that in the
collapse regime it degenerates into the same fact stated twice.
"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from veritas.annotations import parse_detrac_xml, true_crossings
from veritas.config import RunConfig, SceneConfig
from veritas.corrupt import SEVERITIES, CorruptionSpec, grid
from veritas.export import write_table_csv
from veritas.pipeline import Pipeline
from veritas.telemetry import FEATURE_NAMES

ROOT = Path(__file__).resolve().parents[1]


def window_counts(events, windows: list[tuple[int, int]]) -> Counter[int]:
    """Crossings per window index, bucketed by the frame the crossing happened on."""
    counts: Counter[int] = Counter()
    for event in events:
        for i, (start, end) in enumerate(windows):
            if start <= event.frame_idx <= end:
                counts[i] += 1
                break
    return counts


def run_cell(
    scene: SceneConfig,
    clip: Path,
    cfg: RunConfig,
    spec: CorruptionSpec | None,
    max_frames: int | None = None,
):
    pipeline = Pipeline(scene, cfg, corruption=spec, collect_telemetry=True)
    for _ in pipeline.run(clip, max_frames=max_frames):
        pass
    rows = pipeline.telemetry.rows if pipeline.telemetry else []
    windows = [(int(r["window_start"]), int(r["window_end"])) for r in rows]
    return rows, windows, window_counts(pipeline.counter.events, windows), pipeline.summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", type=Path)
    parser.add_argument("--model", default="weights/yolo11n.pt")
    parser.add_argument("--tracker", default="bytetrack")
    parser.add_argument("--window-seconds", type=float, default=5.0)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--corruptions", nargs="*", default=None)
    parser.add_argument("--severities", nargs="*", type=int, default=list(SEVERITIES))
    parser.add_argument(
        "--truth-xml", type=Path, default=None,
        help="UA-DETRAC annotation XML for this clip; adds count_true and error columns.",
    )
    parser.add_argument("--out", type=Path, default=ROOT / "experiments" / "artifacts")
    args = parser.parse_args()
    args.out = args.out.resolve()

    scene = SceneConfig.load(args.scene)
    clip = scene.resolve_clip(args.scene.parent)
    cfg = RunConfig(
        model=args.model,
        tracker=args.tracker,
        window_seconds=args.window_seconds,
        imgsz=args.imgsz,
        conf=args.conf,
    )
    args.out.mkdir(parents=True, exist_ok=True)

    print(f"[1/{1 + len(grid(args.corruptions, tuple(args.severities)))}] clean", flush=True)
    clean_rows, windows, clean_counts, _ = run_cell(scene, clip, cfg, None, args.max_frames)
    print(f"  {len(windows)} windows, {sum(clean_counts.values())} crossings", flush=True)

    truth_counts = None
    if args.truth_xml is not None:
        seq = parse_detrac_xml(args.truth_xml, max_frames=args.max_frames)
        truth_counts = window_counts(true_crossings(seq, scene.line), windows)
        print(
            f"  annotated truth: {sum(truth_counts.values())} crossings "
            f"(counter: {sum(clean_counts.values())})",
            flush=True,
        )

    out_rows: list[dict] = []

    def emit(rows, counts, name: str, severity: int):
        for i, row in enumerate(rows):
            if i >= len(windows):
                break
            out_rows.append(
                {
                    "scene": scene.name,
                    "camera_id": scene.camera_id,
                    "corruption": name,
                    "severity": severity,
                    "window": i,
                    "window_start": int(row["window_start"]),
                    "window_end": int(row["window_end"]),
                    **{k: round(float(row[k]), 6) for k in FEATURE_NAMES},
                    "count": counts.get(i, 0),
                    "count_clean": clean_counts.get(i, 0),
                    "drift": counts.get(i, 0) - clean_counts.get(i, 0),
                    "abs_drift": abs(counts.get(i, 0) - clean_counts.get(i, 0)),
                }
            )
            if truth_counts is not None:
                out_rows[-1]["count_true"] = truth_counts.get(i, 0)
                out_rows[-1]["error"] = counts.get(i, 0) - truth_counts.get(i, 0)

    emit(clean_rows, clean_counts, "clean", 0)

    cells = grid(args.corruptions, tuple(args.severities), seed=args.seed)
    for i, spec in enumerate(cells, 2):
        print(f"[{i}/{len(cells) + 1}] {spec.slug}", flush=True)
        rows, _, counts, _ = run_cell(scene, clip, cfg, spec, args.max_frames)
        emit(rows, counts, spec.name, spec.severity)

    path = args.out / f"{scene.name}_telemetry.csv"
    write_table_csv(out_rows, path)
    drifts = [abs(r["drift"]) for r in out_rows]
    print(f"\n{len(out_rows)} rows ({len(FEATURE_NAMES)} features) -> {path.relative_to(ROOT)}")
    print(f"|drift| mean {sum(drifts) / len(drifts):.2f}  max {max(drifts)}")


if __name__ == "__main__":
    main()
