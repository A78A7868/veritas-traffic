"""Ground-truth line crossings from UA-DETRAC annotations.

UA-DETRAC labels every vehicle in every frame with a box and a persistent target
id. That makes the true number of vehicles crossing any counting line exactly
computable, with no hand counting -- which is what the congested scenes in this
project lacked (docs/GROUND_TRUTH.md: the slit scan is unreadable in stop-and-go
traffic). Two uses:

1. **Validating a scene's line** before harvesting. A line the annotated traffic
   barely crosses produces windows too sparse to carry drift supervision.
2. **Absolute error.** Drift measures error relative to the clean run. With true
   per-window crossings, `count - truth` is the real counting error, and the
   per-scene offset that turns drift into accuracy is measured rather than
   assumed.

The XML layout (DETRAC-Train-Annotations-XML) is::

    <sequence name="MVI_20011">
      <sequence_attribute camera_state="..." sence_weather="sunny"/>
      <ignored_region><box left=".." top=".." width=".." height=".."/></ignored_region>
      <frame density="7" num="1">
        <target_list>
          <target id="1">
            <box left="592.75" top="378.8" width="160.05" height="162.2"/>
            <attribute vehicle_type="car" .../>
          </target>

Frame numbers are 1-based and map to clip frame `num - 1`, because the fetch
script writes img00001.jpg as the clip's first frame.

Limit, stated plainly: the annotated truth and the counter use different
anchors and different crossing rules (the counter needs hysteresis frames), so
a crossing can land a few frames apart in the two. Whole-clip totals are
unaffected; a per-window comparison can move a vehicle across a window edge.
Windows of several seconds keep that rare, and it is symmetric noise, not bias.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .config import LineSpec

ANCHORS = ("bottom_center", "center")


@dataclass
class AnnotatedSequence:
    name: str
    weather: str
    frames: int
    # target id -> (frame_idx, x1, y1, x2, y2) rows, sorted by frame
    tracks: dict[int, np.ndarray] = field(default_factory=dict)
    vehicle_type: dict[int, str] = field(default_factory=dict)


@dataclass
class TrueCrossing:
    frame_idx: int
    track_id: int
    direction: str
    vehicle_type: str


def parse_detrac_xml(path: str | Path, max_frames: int | None = None) -> AnnotatedSequence:
    """Read one sequence's annotation file into per-target box tracks."""
    root = ET.parse(Path(path)).getroot()
    attr = root.find("sequence_attribute")
    weather = attr.get("sence_weather", "unknown") if attr is not None else "unknown"
    rows: dict[int, list[tuple[float, ...]]] = {}
    types: dict[int, str] = {}
    last = 0
    for frame in root.iter("frame"):
        idx = int(frame.get("num")) - 1
        if max_frames is not None and idx >= max_frames:
            continue
        last = max(last, idx + 1)
        for target in frame.iter("target"):
            tid = int(target.get("id"))
            box = target.find("box")
            if box is None:
                continue
            left, top = float(box.get("left")), float(box.get("top"))
            w, h = float(box.get("width")), float(box.get("height"))
            rows.setdefault(tid, []).append((idx, left, top, left + w, top + h))
            a = target.find("attribute")
            if a is not None and tid not in types:
                types[tid] = a.get("vehicle_type", "car")
    tracks = {
        tid: np.array(sorted(r), dtype=float) for tid, r in rows.items() if r
    }
    return AnnotatedSequence(
        name=root.get("name", Path(path).stem),
        weather=weather,
        frames=last,
        tracks=tracks,
        vehicle_type=types,
    )


def _anchor(track: np.ndarray, anchor: str) -> tuple[np.ndarray, np.ndarray]:
    if anchor not in ANCHORS:
        raise ValueError(f"anchor must be one of {ANCHORS}")
    x = (track[:, 1] + track[:, 3]) / 2.0
    y = track[:, 4] if anchor == "bottom_center" else (track[:, 2] + track[:, 4]) / 2.0
    return x, y


def _signed_side(x: np.ndarray, y: np.ndarray, line: LineSpec) -> np.ndarray:
    """Cross product sign, matching the convention used in telemetry."""
    return (line.x2 - line.x1) * (y - line.y1) - (line.y2 - line.y1) * (x - line.x1)


def _within_segment(x: np.ndarray, y: np.ndarray, line: LineSpec) -> np.ndarray:
    """Whether the anchor's projection falls between the line's endpoints."""
    dx, dy = line.x2 - line.x1, line.y2 - line.y1
    t = ((x - line.x1) * dx + (y - line.y1) * dy) / max(1e-6, dx * dx + dy * dy)
    return (t >= 0.0) & (t <= 1.0)


def true_crossings(
    seq: AnnotatedSequence, line: LineSpec, anchor: str = "bottom_center"
) -> list[TrueCrossing]:
    """One crossing per target: the first frame its anchor changes side.

    Once per target rather than once per side change, because UA-DETRAC is
    highway traffic where U-turns do not happen, and annotation jitter on a
    vehicle crawling along the line would otherwise be counted -- the exact
    failure the counter's hysteresis exists to suppress.
    """
    out: list[TrueCrossing] = []
    for tid, track in seq.tracks.items():
        if len(track) < 2:
            continue
        x, y = _anchor(track, anchor)
        side = np.sign(_signed_side(x, y, line))
        on_segment = _within_segment(x, y, line)
        # Compare against the last non-zero side, so an anchor that lands
        # exactly on the line for a frame still registers when it leaves it.
        prev = 0.0
        prev_on = False
        for i in range(len(side)):
            if side[i] == 0:
                prev_on = prev_on or bool(on_segment[i])
                continue
            changed = prev != 0 and side[i] != prev
            near = bool(on_segment[i]) or prev_on
            prev, prev_on = side[i], bool(on_segment[i])
            if not (changed and near):
                continue
            direction = line.in_label if side[i] > 0 else line.out_label
            out.append(
                TrueCrossing(
                    frame_idx=int(track[i, 0]),
                    track_id=tid,
                    direction=direction,
                    vehicle_type=seq.vehicle_type.get(tid, "car"),
                )
            )
            break
    return sorted(out, key=lambda c: c.frame_idx)


def sweep_horizontal_lines(
    seq: AnnotatedSequence, width: int, ys: list[int], anchor: str = "bottom_center"
) -> dict[int, int]:
    """True crossings for a full-width horizontal line at each candidate y.

    Used to place a line where the annotated traffic actually passes, rather
    than at the median detection height of one probe frame.
    """
    return {
        y: len(true_crossings(seq, LineSpec(x1=0, y1=y, x2=width, y2=y), anchor)) for y in ys
    }


def per_window_counts(
    frames: list[int], window_frames: int, n_windows: int | None = None
) -> list[int]:
    """Bucket crossing frames into fixed, frame-aligned windows."""
    if window_frames < 1:
        raise ValueError("window_frames must be >= 1")
    n = n_windows if n_windows is not None else (max(frames) // window_frames + 1 if frames else 0)
    counts = [0] * n
    for f in frames:
        k = f // window_frames
        if k < n:
            counts[k] += 1
    return counts
