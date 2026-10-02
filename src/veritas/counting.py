"""Direction-aware counting with a confirmation gate.

Three ideas carry the accuracy here:

1. **Track-ID de-duplication** -- a vehicle is counted once, on the frame its
   anchor crosses the line, never again. ``supervision.LineZone`` handles this.
2. **A confirmation gate** -- a track must have been seen ``min_track_hits``
   times before its crossing is admitted. Flicker detections in dense or
   degraded scenes spawn one-frame tracks; admitting those is what drives
   over-counting, and gating them is the cheapest accuracy win in the pipeline.
3. **Crossing hysteresis** -- a track's anchor must settle on the far side for
   ``crossing_threshold`` consecutive frames before the crossing registers.
   Without it, a vehicle stopped *on* the line in congested traffic jitters
   across it and is counted once per jitter. Verified in the test suite: the
   same stop-and-go track counts 5 times at threshold 1 and once at 3. This is
   the congestion failure mode behind the low end of published accuracy ranges.

An optional per-track ``cooldown_frames`` suppresses repeat crossings from the
same ID within a time window. It is off by default because a genuine U-turn is
a real second crossing; turn it on only for stop-and-go lanes, and say so.

The gate has a known cost, stated plainly because the paper write-up needs it:
a track that crosses the line *before* it is confirmed is missed. Keep
``min_track_hits`` small and place lines away from frame edges, where vehicles
enter.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

import numpy as np
import supervision as sv

from .config import VEHICLE_CLASSES, LineSpec


@dataclass
class CrossingEvent:
    """One vehicle crossing the line. The unit of ground truth."""

    frame_idx: int
    timestamp_s: float
    track_id: int
    class_id: int
    class_name: str
    direction: str  # the line's in_label or out_label
    confidence: float


@dataclass
class CountState:
    """Running tallies, broken down the way a traffic engineer reads them."""

    total: int = 0
    per_direction: Counter[str] = field(default_factory=Counter)
    per_class: Counter[str] = field(default_factory=Counter)
    per_class_direction: Counter[tuple[str, str]] = field(default_factory=Counter)

    def add(self, event: CrossingEvent) -> None:
        self.total += 1
        self.per_direction[event.direction] += 1
        self.per_class[event.class_name] += 1
        self.per_class_direction[(event.class_name, event.direction)] += 1

    def as_dict(self) -> dict:
        return {
            "total": self.total,
            "per_direction": dict(self.per_direction),
            "per_class": dict(self.per_class),
            "per_class_direction": {
                f"{c}|{d}": n for (c, d), n in self.per_class_direction.items()
            },
        }


class VehicleCounter:
    """Wraps a LineZone, applies the gate, and attributes each crossing to a class."""

    def __init__(
        self,
        line: LineSpec,
        min_track_hits: int = 3,
        class_names: dict[int, str] | None = None,
        roi: list[tuple[int, int]] | None = None,
        crossing_threshold: int = 3,
        cooldown_frames: int = 0,
    ):
        self.line_spec = line
        self.min_track_hits = min_track_hits
        self.class_names = class_names or dict(VEHICLE_CLASSES)
        self.cooldown_frames = cooldown_frames
        self.line_zone = sv.LineZone(
            start=sv.Point(line.x1, line.y1),
            end=sv.Point(line.x2, line.y2),
            minimum_crossing_threshold=crossing_threshold,
        )
        self.roi_polygon = np.array(roi, dtype=int) if roi else None
        self._roi_zone: sv.PolygonZone | None = None
        self.state = CountState()
        self.events: list[CrossingEvent] = []
        self.gated_away = 0  # detections the confirmation gate withheld
        self.cooled_down = 0  # crossings the cooldown suppressed
        self._last_count_frame: dict[int, int] = {}

    def _roi_mask(self, detections: sv.Detections, frame_shape: tuple[int, int]) -> np.ndarray:
        if self.roi_polygon is None:
            return np.ones(len(detections), dtype=bool)
        if self._roi_zone is None:
            self._roi_zone = sv.PolygonZone(polygon=self.roi_polygon)
        return self._roi_zone.trigger(detections)

    def update(
        self,
        detections: sv.Detections,
        hits: np.ndarray,
        frame_idx: int,
        timestamp_s: float,
        frame_shape: tuple[int, int],
    ) -> list[CrossingEvent]:
        """Feed one frame. Returns the crossings that happened on this frame."""
        if len(detections) == 0 or detections.tracker_id is None:
            return []

        confirmed = hits >= self.min_track_hits
        in_roi = self._roi_mask(detections, frame_shape)
        keep = confirmed & in_roi & np.array(
            [t is not None for t in detections.tracker_id], dtype=bool
        )
        self.gated_away += int((~confirmed).sum())
        if not keep.any():
            return []

        gated = detections[keep]
        crossed_in, crossed_out = self.line_zone.trigger(gated)

        new_events: list[CrossingEvent] = []
        for i in range(len(gated)):
            if crossed_in[i]:
                direction = self.line_spec.in_label
            elif crossed_out[i]:
                direction = self.line_spec.out_label
            else:
                continue
            track_id = int(gated.tracker_id[i])
            if self.cooldown_frames:
                previous = self._last_count_frame.get(track_id)
                if previous is not None and frame_idx - previous < self.cooldown_frames:
                    self.cooled_down += 1
                    continue
            self._last_count_frame[track_id] = frame_idx

            cls = int(gated.class_id[i]) if gated.class_id is not None else -1
            event = CrossingEvent(
                frame_idx=frame_idx,
                timestamp_s=timestamp_s,
                track_id=track_id,
                class_id=cls,
                class_name=self.class_names.get(cls, str(cls)),
                direction=direction,
                confidence=float(gated.confidence[i]) if gated.confidence is not None else 0.0,
            )
            self.state.add(event)
            self.events.append(event)
            new_events.append(event)
        return new_events
