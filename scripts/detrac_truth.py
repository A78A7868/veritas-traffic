"""Validate a UA-DETRAC scene's counting line against the annotations.

The staged profiles placed each line at the median detection height of a single
probe frame. That is a guess about where traffic is, not a measurement of where
it crosses. This script measures it:

* true crossings of the profile's line, in total and per window, so a line that
  yields too few crossings per window to carry drift supervision is caught
  before an hour of harvesting is spent on it;
* a sweep of full-width horizontal lines, so a better y can be chosen from the
  annotated traffic itself;
* optionally, the counter's own `events.csv` for the same clip, so the clean
  counting error on this camera is known before anything is trained on it.

    python scripts/detrac_truth.py scenes/detrac_cam01.yaml \\
        data/annotations/MVI_20011.xml --events outputs/detrac_cam01/clean/events.csv
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from veritas.annotations import (
    parse_detrac_xml,
    per_window_counts,
    sweep_horizontal_lines,
    true_crossings,
)
from veritas.config import SceneConfig


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", type=Path)
    parser.add_argument("xml", type=Path)
    parser.add_argument("--max-frames", type=int, default=900, help="Frames in the fetched clip.")
    parser.add_argument("--fps", type=float, default=25.0)
    parser.add_argument("--window-seconds", type=float, default=5.0)
    parser.add_argument("--width", type=int, default=960)
    parser.add_argument("--height", type=int, default=540)
    parser.add_argument("--step", type=int, default=20, help="Sweep spacing in pixels.")
    parser.add_argument("--events", type=Path, default=None, help="Counter events.csv to compare.")
    args = parser.parse_args()

    scene = SceneConfig.load(args.scene)
    seq = parse_detrac_xml(args.xml, max_frames=args.max_frames)
    window = max(1, round(args.window_seconds * args.fps))
    n_windows = max(1, -(-seq.frames // window))

    truth = true_crossings(seq, scene.line)
    per_window = per_window_counts([c.frame_idx for c in truth], window, n_windows)
    print(f"{scene.name}  {seq.name}  weather={seq.weather}  frames={seq.frames}  "
          f"targets={len(seq.tracks)}")
    print(f"line y={scene.line.y1}..{scene.line.y2}: {len(truth)} true crossings, "
          f"{sum(per_window) / n_windows:.1f} per {args.window_seconds:g}s window "
          f"(min {min(per_window)}, max {max(per_window)})")

    ys = list(range(args.step, args.height, args.step))
    sweep = sweep_horizontal_lines(seq, args.width, ys)
    best = sorted(sweep.items(), key=lambda kv: -kv[1])[:5]
    print("best full-width lines by true crossings: "
          + ", ".join(f"y={y}: {n}" for y, n in best))

    if args.events is not None:
        with args.events.open() as fh:
            frames = [int(float(r["frame_idx"])) for r in csv.DictReader(fh)]
        frames = [f for f in frames if f < seq.frames]
        counted = per_window_counts(frames, window, n_windows)
        abs_err = sum(abs(a - b) for a, b in zip(counted, per_window, strict=True))
        total_err = len(frames) - len(truth)
        accuracy = 1 - abs(total_err) / len(truth) if truth else float("nan")
        print(f"counter: {len(frames)} vs truth {len(truth)}  (error {total_err:+d}, "
              f"counting accuracy {accuracy:.3f}); per-window |error| sum {abs_err}")


if __name__ == "__main__":
    main()
