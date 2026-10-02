"""Render the Traffic-C grid as one image: corruptions down, severity across.

This is both a figure for the paper and a sanity check on the severity tables.
Severity 5 must be clearly harder than severity 1 and still show vehicles --
if a cell is unreadable to a person, the count-invariance assumption has been
pushed past the point where it holds, and the table needs retuning.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from veritas.corrupt import CORRUPTIONS, SEVERITIES

ROOT = Path(__file__).resolve().parents[1]


def label(img: np.ndarray, text: str) -> np.ndarray:
    cv2.putText(img, text, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(img, text, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clip", default="data/clips/vehicles-2.mp4")
    parser.add_argument("--frame", type=int, default=600)
    parser.add_argument("--width", type=int, default=380, help="Per-cell width.")
    parser.add_argument("--crop", action="store_true", help="Crop to the road, not the sky.")
    parser.add_argument(
        "--native",
        action="store_true",
        help=(
            "Crop a cell-sized region and show it 1:1. Required for judging "
            "JPEG blocking, noise and resolution loss -- downsampling a cell "
            "destroys exactly the artefacts those corruptions produce."
        ),
    )
    parser.add_argument("--cx", type=float, default=0.5, help="Native crop centre, x fraction.")
    parser.add_argument("--cy", type=float, default=0.78, help="Native crop centre, y fraction.")
    parser.add_argument("--out", default="paper/figures/traffic_c_grid.jpg")
    args = parser.parse_args()

    capture = cv2.VideoCapture(str(ROOT / args.clip))
    capture.set(cv2.CAP_PROP_POS_FRAMES, args.frame)
    ok, frame = capture.read()
    capture.release()
    if not ok:
        raise SystemExit(f"could not read frame {args.frame} of {args.clip}")

    if args.crop and not args.native:
        h, w = frame.shape[:2]
        frame = frame[int(h * 0.5) :, int(w * 0.25) : int(w * 0.85)]

    h, w = frame.shape[:2]
    cell_h = int(h * args.width / w) if not args.native else round(args.width * 0.72)

    # In native mode the corruption is applied to the WHOLE frame and the crop is
    # taken afterwards. Corrupting a small crop instead would be wrong: fog's
    # depth gradient and downscale's factor both depend on full frame geometry.
    def cell_from(out: np.ndarray) -> np.ndarray:
        if not args.native:
            return cv2.resize(out, (args.width, cell_h))
        x0 = int(np.clip(w * args.cx - args.width / 2, 0, w - args.width))
        y0 = int(np.clip(h * args.cy - cell_h / 2, 0, h - cell_h))
        return out[y0 : y0 + cell_h, x0 : x0 + args.width].copy()

    rows = []
    for name in sorted(CORRUPTIONS):
        cells = []
        for severity in SEVERITIES:
            out = CORRUPTIONS[name](frame, severity=severity, seed=0, frame_idx=0)
            cells.append(label(cell_from(out), f"{name} s{severity}"))
        rows.append(np.hstack(cells))
    sheet = np.vstack(rows)

    target = ROOT / args.out
    target.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(target), sheet)
    print(f"{target.relative_to(ROOT)}  {sheet.shape[1]}x{sheet.shape[0]}")


if __name__ == "__main__":
    main()
