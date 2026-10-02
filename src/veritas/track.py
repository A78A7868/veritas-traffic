"""Track bookkeeping.

The tracker itself lives in Ultralytics; what it does *not* give us is a history
we can interrogate. TrackRegistry keeps the per-track history that both the
counting gate (how long has this track lived?) and the Auditor (how churny is
tracking right now?) depend on. It is the bridge between stages 2 and 4.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import supervision as sv


@dataclass
class TrackRecord:
    track_id: int
    class_id: int
    first_frame: int
    last_frame: int
    hits: int = 1
    confidences: list[float] = field(default_factory=list)
    areas: list[float] = field(default_factory=list)

    @property
    def lifespan(self) -> int:
        """Frames between first and last sighting, inclusive."""
        return self.last_frame - self.first_frame + 1


class TrackRegistry:
    """Accumulates per-track history for the whole clip.

    Deliberately keeps finished tracks: the telemetry features are computed over
    windows after the fact, and short-lived tracks are the most informative
    signal we have about degradation -- dropping them would discard the evidence.
    """

    def __init__(self) -> None:
        self.records: dict[int, TrackRecord] = {}
        self.births_per_frame: dict[int, int] = {}

    def update(self, detections: sv.Detections, frame_idx: int) -> np.ndarray:
        """Record this frame's tracks; return each detection's hit count.

        The returned array lets the counting gate decide, per detection, whether
        the track is confirmed yet.
        """
        n = len(detections)
        hits = np.zeros(n, dtype=int)
        if n == 0 or detections.tracker_id is None:
            self.births_per_frame.setdefault(frame_idx, 0)
            return hits

        births = 0
        areas = detections.area if n else np.zeros(0)
        for i in range(n):
            tid = detections.tracker_id[i]
            if tid is None:
                continue
            tid = int(tid)
            conf = float(detections.confidence[i]) if detections.confidence is not None else 0.0
            cls = int(detections.class_id[i]) if detections.class_id is not None else -1
            rec = self.records.get(tid)
            if rec is None:
                rec = TrackRecord(
                    track_id=tid, class_id=cls, first_frame=frame_idx, last_frame=frame_idx
                )
                self.records[tid] = rec
                births += 1
            else:
                rec.hits += 1
                rec.last_frame = frame_idx
            rec.confidences.append(conf)
            rec.areas.append(float(areas[i]))
            hits[i] = rec.hits

        self.births_per_frame[frame_idx] = births
        return hits

    def records_in_window(self, start_frame: int, end_frame: int) -> list[TrackRecord]:
        """Tracks that were alive at any point in [start_frame, end_frame]."""
        return [
            r
            for r in self.records.values()
            if r.last_frame >= start_frame and r.first_frame <= end_frame
        ]
