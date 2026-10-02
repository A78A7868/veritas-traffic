"""Space-time slit scan at the counting line, for hand-verifying counts.

Ground truth must not come from the detector it is used to score -- that would
be circular, and would bake the detector's failures into the labels it is
measured against. This tool reduces a clip to a single image from which a person
can count crossings directly.

How it works: take the pixel rows lying on the counting line, collapse them to
one row per frame, and stack those rows down the page. Horizontal position is
preserved; vertical position becomes time. Every vehicle crossing the line
sweeps a streak through this image, and counting vehicles becomes counting
streaks -- one image instead of a thousand frames.

The method is independent of YOLO, of tracking, and of every threshold in the
pipeline. It sees only pixels.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from veritas.config import SceneConfig

ROOT = Path(__file__).resolve().parents[1]


def slit_scan(
    clip: Path,
    y: int,
    band: int = 6,
    max_frames: int | None = None,
    x0: int = 0,
    x1: int | None = None,
) -> np.ndarray:
    """Collapse each frame to the rows on the counting line; stack over time.

    ``x0``/``x1`` restrict the scan to part of the line. This is not a
    convenience: on a busy multi-lane road the full-width scan is unreadable,
    because stop-and-go vehicles dwell on the line for seconds and smear into
    one another across lanes. Per-lane scans separate cleanly. Ground truth is
    therefore collected per lane and summed, never read off the full width.
    """
    capture = cv2.VideoCapture(str(clip))
    if not capture.isOpened():
        raise SystemExit(f"could not open {clip}")
    rows: list[np.ndarray] = []
    idx = 0
    while True:
        ok, frame = capture.read()
        if not ok or (max_frames is not None and idx >= max_frames):
            break
        lo, hi = max(0, y - band), min(frame.shape[0], y + band + 1)
        strip = frame[lo:hi, x0 : (x1 if x1 is not None else frame.shape[1])]
        rows.append(strip.mean(axis=0).astype(np.uint8))
        idx += 1
    capture.release()
    if not rows:
        raise SystemExit("no frames read")
    return np.stack(rows, axis=0)


def annotate(scan: np.ndarray, fps: float, every_seconds: float = 2.0) -> np.ndarray:
    """Tick marks every N seconds, so a long scan can be counted in sections."""
    out = scan.copy()
    step = max(1, int(round(fps * every_seconds)))
    for frame_idx in range(0, out.shape[0], step):
        cv2.line(out, (0, frame_idx), (28, frame_idx), (0, 255, 255), 1)
        cv2.putText(
            out,
            f"{frame_idx / fps:.0f}s",
            (32, frame_idx + 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (0, 255, 255),
            1,
            cv2.LINE_AA,
        )
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", type=Path, help="Scene profile YAML.")
    parser.add_argument("--band", type=int, default=6, help="Rows averaged either side.")
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--scale", type=float, default=1.0, help="Horizontal rescale.")
    parser.add_argument("--vscale", type=float, default=1.0, help="Temporal rescale.")
    parser.add_argument("--x0", type=int, default=0, help="Lane window start, px.")
    parser.add_argument("--x1", type=int, default=None, help="Lane window end, px.")
    parser.add_argument("--tag", default="", help="Suffix for the output filename.")
    parser.add_argument("--split", type=int, default=0, help="Split into N vertical sections.")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "outputs" / "ground_truth")
    args = parser.parse_args()

    scene = SceneConfig.load(args.scene)
    clip = scene.resolve_clip(args.scene.parent)
    y = round((scene.line.y1 + scene.line.y2) / 2)

    capture = cv2.VideoCapture(str(clip))
    fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
    capture.release()

    scan = slit_scan(
        clip, y=y, band=args.band, max_frames=args.max_frames, x0=args.x0, x1=args.x1
    )
    if args.scale != 1.0 or args.vscale != 1.0:
        scan = cv2.resize(
            scan,
            (int(scan.shape[1] * args.scale), int(scan.shape[0] * args.vscale)),
            interpolation=cv2.INTER_NEAREST,
        )
    scan = annotate(scan, fps * args.vscale)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.split > 1:
        chunk = scan.shape[0] // args.split
        for i in range(args.split):
            part = scan[i * chunk : (i + 1) * chunk if i < args.split - 1 else scan.shape[0]]
            path = args.out_dir / f"{scene.name}{args.tag}_slit_{i + 1}of{args.split}.png"
            cv2.imwrite(str(path), part)
            print(f"{path.relative_to(ROOT)}  {part.shape[1]}x{part.shape[0]}")
    else:
        path = args.out_dir / f"{scene.name}{args.tag}_slit.png"
        cv2.imwrite(str(path), scan)
        print(f"{path.relative_to(ROOT)}  {scan.shape[1]}x{scan.shape[0]}")
    print(f"line y={y}  fps={fps:.2f}  frames={scan.shape[0]}")


if __name__ == "__main__":
    main()
