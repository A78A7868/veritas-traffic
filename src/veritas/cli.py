"""veritas CLI.

Phase 1 exposes `run` (one clip, one config) and `eval` (scored against a
scene's ground truth). `run --auditor` adds the fourth stage: per-window
predicted error, interval, and an abstain flag, written to `audit.csv` and
rolled up into `summary.json`. Later phases add `corrupt`, `harvest`, `train-auditor`
and `bench` as subcommands on this same app.
"""

from __future__ import annotations

from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

from .config import LineSpec, RunConfig, SceneConfig
from .corrupt import CorruptionSpec
from .counting import CountState
from .export import write_events_csv, write_json

app = typer.Typer(add_completion=False, help="VERITAS - self-auditing vehicle counting.")
console = Console()


def _load_scene(
    scene: Path | None, source: Path | None, line: str | None
) -> tuple[SceneConfig, Path]:
    """Either a scene profile (preferred, reproducible) or an ad-hoc source+line."""
    if scene is not None:
        cfg = SceneConfig.load(scene)
        return cfg, cfg.resolve_clip(scene.parent)
    if source is None or line is None:
        raise typer.BadParameter("provide --scene, or both --source and --line")
    return SceneConfig(name=source.stem, clip=str(source), line=LineSpec.parse(line)), source


def _count_table(name: str, state: CountState, line: LineSpec) -> Table:
    table = Table(title=f"{name}: {state.total} vehicles")
    table.add_column("class", style="bold")
    table.add_column(line.in_label, justify="right")
    table.add_column(line.out_label, justify="right")
    table.add_column("total", justify="right")
    for cls in sorted(state.per_class):
        n_in = state.per_class_direction.get((cls, line.in_label), 0)
        n_out = state.per_class_direction.get((cls, line.out_label), 0)
        table.add_row(cls, str(n_in), str(n_out), str(state.per_class[cls]))
    table.add_section()
    table.add_row(
        "all",
        str(state.per_direction.get(line.in_label, 0)),
        str(state.per_direction.get(line.out_label, 0)),
        str(state.total),
    )
    return table


def _execute(
    scene_cfg: SceneConfig,
    clip_path: Path,
    cfg: RunConfig,
    out_dir: Path,
    save_video: bool,
    max_frames: int | None,
    corruption: str | None = None,
    seed: int = 0,
    auditor_path: Path | None = None,
):
    """Shared by `run` and `eval` so both paths produce byte-identical counts."""
    import cv2

    from .pipeline import Pipeline
    from .render import Renderer

    auditor = None
    if auditor_path is not None:
        from .auditor import Auditor

        auditor = Auditor.load(auditor_path)
    spec = CorruptionSpec.parse(corruption, seed=seed) if corruption else None
    pipeline = Pipeline(scene_cfg, cfg, corruption=spec, collect_telemetry=auditor is not None)
    console.print(
        f"[bold]{scene_cfg.name}[/] | {clip_path.name} | {cfg.model} | {cfg.tracker} "
        f"| device={pipeline.detector.device} | gate={cfg.min_track_hits} "
        f"| corruption={spec.slug if spec else 'none'}"
    )

    run_dir = out_dir / scene_cfg.name / (spec.slug if spec else "clean")
    run_dir.mkdir(parents=True, exist_ok=True)
    renderer = None
    writer = None

    for frame_out in pipeline.run(clip_path, max_frames=max_frames):
        if not save_video:
            continue
        if renderer is None:
            renderer = Renderer(
                scene_cfg.line, pipeline.detector.names, frame_width=frame_out.frame.shape[1]
            )
        canvas = renderer.draw(
            frame_out.frame,
            frame_out.detections,
            frame_out.hits,
            pipeline.counter.line_zone,
            pipeline.counter.state,
        )
        if writer is None:
            h, w = canvas.shape[:2]
            writer = cv2.VideoWriter(
                str(run_dir / "annotated.mp4"),
                cv2.VideoWriter_fourcc(*"mp4v"),
                30.0,
                (w, h),
            )
        writer.write(canvas)
    if writer is not None:
        writer.release()

    write_events_csv(pipeline.counter.events, run_dir / "events.csv")
    summary = pipeline.summary.as_dict()
    if auditor is not None:
        summary["audit"] = _audit(pipeline, auditor, run_dir)
        a = summary["audit"]
        console.print(
            f"audit: {a['windows']} windows, {a['abstained']} abstained, "
            f"predicted |error| {a['predicted_abs_error_total']:.1f} vehicles "
            f"-> {run_dir / 'audit.csv'}"
        )
    write_json(summary, run_dir / "summary.json")
    console.print(_count_table(scene_cfg.name, pipeline.counter.state, scene_cfg.line))
    console.print(
        f"fps={pipeline.summary.fps:.1f}  inference={pipeline.summary.mean_inference_ms:.1f}ms  "
        f"gated={pipeline.summary.gated_away}  -> {run_dir}"
    )
    return pipeline, run_dir


def _audit(pipeline, auditor, run_dir: Path) -> dict:
    """Score every telemetry window with the Auditor and write audit.csv."""
    import numpy as np

    from .export import write_table_csv

    rows = pipeline.telemetry.rows if pipeline.telemetry else []
    if not rows:
        return {"windows": 0, "abstained": 0, "predicted_abs_error_total": 0.0}
    X = np.array([[float(r[f]) for f in auditor.features] for r in rows], dtype=float)
    verdicts = auditor.verdicts(X)
    frames = [e.frame_idx for e in pipeline.counter.events]
    table = []
    for i, (row, v) in enumerate(zip(rows, verdicts, strict=True)):
        start, end = int(row["window_start"]), int(row["window_end"])
        table.append(
            {
                "window": i,
                "window_start": start,
                "window_end": end,
                "count": sum(start <= f <= end for f in frames),
                "predicted_error": round(v.predicted_error, 3),
                "lower": round(v.lower, 3),
                "upper": round(v.upper, 3),
                "abstain": int(v.abstain),
            }
        )
    write_table_csv(table, run_dir / "audit.csv")
    retained = [t for t in table if not t["abstain"]]
    return {
        "auditor_family": auditor.family,
        "signed": auditor.signed,
        "abstain_threshold": auditor.abstain_threshold,
        "windows": len(table),
        "abstained": len(table) - len(retained),
        "retained_count": sum(t["count"] for t in retained),
        "predicted_abs_error_total": float(sum(v.magnitude for v in verdicts)),
    }


@app.command()
def run(
    scene: Path = typer.Option(None, help="Scene profile YAML (reproducible path)."),
    source: Path = typer.Option(None, help="Video file, if not using --scene."),
    line: str = typer.Option(None, help="Counting line 'x1,y1,x2,y2', if not using --scene."),
    model: str = typer.Option("yolo11n.pt", help="YOLOv11 weights."),
    tracker: str = typer.Option("bytetrack", help="bytetrack | botsort"),
    device: str = typer.Option(None, help="mps | cuda | cpu (default: auto)."),
    conf: float = typer.Option(0.25, help="Detection confidence threshold."),
    min_track_hits: int = typer.Option(3, help="Confirmation gate length, in frames."),
    crossing_threshold: int = typer.Option(3, help="Crossing hysteresis, in frames."),
    cooldown_frames: int = typer.Option(0, help="Repeat-crossing suppression, in frames."),
    max_frames: int = typer.Option(None, help="Stop early (useful for smoke tests)."),
    corrupt: str = typer.Option(None, help="Traffic-C cell, e.g. 'fog:3'."),
    seed: int = typer.Option(0, help="Corruption seed."),
    save_video: bool = typer.Option(False, help="Write an annotated MP4."),
    out_dir: Path = typer.Option(Path("outputs"), help="Where results land."),
    auditor: Path = typer.Option(
        None, help="Saved Auditor (03_train_auditor.py --save-model) to audit each window."
    ),
) -> None:
    """Count vehicles in one clip."""
    scene_cfg, clip_path = _load_scene(scene, source, line)
    cfg = RunConfig(
        model=model,
        tracker=tracker,
        device=device,
        conf=conf,
        min_track_hits=min_track_hits,
        crossing_threshold=crossing_threshold,
        cooldown_frames=cooldown_frames,
    )
    _execute(
        scene_cfg, clip_path, cfg, out_dir, save_video, max_frames, corrupt, seed, auditor
    )


@app.command("eval")
def eval_scene(
    scene: Path = typer.Argument(..., help="Scene profile YAML with a ground_truth block."),
    model: str = typer.Option("yolo11n.pt"),
    tracker: str = typer.Option("bytetrack"),
    device: str = typer.Option(None),
    conf: float = typer.Option(0.25),
    min_track_hits: int = typer.Option(3),
    crossing_threshold: int = typer.Option(3),
    cooldown_frames: int = typer.Option(0),
    max_frames: int = typer.Option(None),
    corrupt: str = typer.Option(None, help="Traffic-C cell, e.g. 'fog:3'."),
    seed: int = typer.Option(0),
    out_dir: Path = typer.Option(Path("outputs")),
) -> None:
    """Score one scene against its hand-verified counts."""
    from .metrics import evaluate_scene

    scene_cfg = SceneConfig.load(scene)
    if scene_cfg.ground_truth is None:
        raise typer.BadParameter(f"{scene} has no ground_truth block")
    clip_path = scene_cfg.resolve_clip(scene.parent)
    cfg = RunConfig(
        model=model,
        tracker=tracker,
        device=device,
        conf=conf,
        min_track_hits=min_track_hits,
        crossing_threshold=crossing_threshold,
        cooldown_frames=cooldown_frames,
    )
    pipeline, run_dir = _execute(
        scene_cfg, clip_path, cfg, out_dir, False, max_frames, corrupt, seed
    )

    report = evaluate_scene(
        pipeline.counter.state.as_dict(),
        scene_cfg.ground_truth.total,
        scene_cfg.ground_truth.per_class,
    )
    write_json(report, run_dir / "eval.json")

    table = Table(title=f"{scene_cfg.name} vs ground truth")
    table.add_column("class", style="bold")
    table.add_column("pred", justify="right")
    table.add_column("truth", justify="right")
    table.add_column("P", justify="right")
    table.add_column("R", justify="right")
    table.add_column("F1", justify="right")
    for cls, row in report["per_class"].items():
        table.add_row(
            cls,
            str(row["predicted"]),
            str(row["truth"]),
            f"{row['precision']:.2f}",
            f"{row['recall']:.2f}",
            f"{row['f1']:.2f}",
        )
    table.add_section()
    table.add_row(
        "all",
        str(report["predicted_total"]),
        str(report["truth_total"]),
        "",
        "",
        f"acc {report['counting_accuracy']:.3f}",
    )
    console.print(table)


@app.command()
def version() -> None:
    """Print the package version."""
    from . import __version__

    console.print(__version__)


if __name__ == "__main__":
    app()
