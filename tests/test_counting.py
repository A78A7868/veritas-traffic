"""Counting-gate behaviour, verified on synthetic tracks so no model is needed.

These are the tests that protect the accuracy claim: de-duplication, direction
attribution, and the confirmation gate's documented trade-off.
"""

from __future__ import annotations

import numpy as np
import supervision as sv

from veritas.config import LineSpec
from veritas.counting import VehicleCounter
from veritas.track import TrackRegistry

CLASS_NAMES = {2: "car", 7: "truck"}
LINE = LineSpec(x1=0, y1=100, x2=200, y2=100, in_label="down", out_label="up")


def detections_at(y: float, track_id: int = 1, class_id: int = 2) -> sv.Detections:
    """One 20x20 box centred at (100, y)."""
    return sv.Detections(
        xyxy=np.array([[90.0, y - 10, 110.0, y + 10]]),
        confidence=np.array([0.9]),
        class_id=np.array([class_id]),
        tracker_id=np.array([track_id]),
    )


def drive(counter: VehicleCounter, ys, track_id=1, class_id=2, registry=None):
    """Walk a track through a list of y positions, returning all crossing events.

    Sequences must extend several frames past the line: crossings only register
    once the anchor has settled on the far side for ``crossing_threshold``
    frames, which is the whole point of the hysteresis.
    """
    registry = registry or TrackRegistry()
    events = []
    for frame_idx, y in enumerate(ys):
        det = detections_at(y, track_id, class_id)
        hits = registry.update(det, frame_idx)
        events += counter.update(det, hits, frame_idx, frame_idx / 30.0, (200, 200))
    return events


def test_single_crossing_counted_once():
    counter = VehicleCounter(LINE, min_track_hits=1, class_names=CLASS_NAMES)
    events = drive(counter, [40, 60, 80, 140, 160, 180])
    assert len(events) == 1
    assert counter.state.total == 1
    assert counter.state.per_class["car"] == 1


def test_direction_is_attributed():
    down = VehicleCounter(LINE, min_track_hits=1, class_names=CLASS_NAMES)
    drive(down, [40, 60, 80, 140, 160, 180, 200])
    up = VehicleCounter(LINE, min_track_hits=1, class_names=CLASS_NAMES)
    drive(up, [200, 180, 160, 80, 60, 40, 20])
    assert sum(down.state.per_direction.values()) == 1
    assert sum(up.state.per_direction.values()) == 1
    # the two runs must land on opposite sides of the line's direction split
    assert set(down.state.per_direction) != set(up.state.per_direction)


def test_loitering_on_the_line_does_not_double_count():
    """A vehicle stuck in traffic jitters across the line; it is still one vehicle."""
    counter = VehicleCounter(LINE, min_track_hits=1, class_names=CLASS_NAMES)
    drive(counter, [80, 120, 80, 120, 80, 120, 140, 160])
    # LineZone re-triggers on genuine re-crossings; what must never happen is a
    # count inflating without bound from a single stationary track.
    assert counter.state.total == 1


def test_gate_withholds_unconfirmed_tracks():
    """The whole point of the gate: a flicker track that crosses is not counted."""
    counter = VehicleCounter(LINE, min_track_hits=5, class_names=CLASS_NAMES)
    events = drive(counter, [90, 110])  # two frames only, crosses immediately
    assert events == []
    assert counter.gated_away == 2


def test_gate_admits_confirmed_tracks():
    counter = VehicleCounter(LINE, min_track_hits=3, class_names=CLASS_NAMES)
    events = drive(counter, [20, 40, 60, 80, 140, 160, 180, 200])
    assert len(events) == 1


def test_classes_are_kept_separate():
    counter = VehicleCounter(LINE, min_track_hits=1, class_names=CLASS_NAMES)
    registry = TrackRegistry()
    drive(counter, [40, 60, 80, 140, 160, 180], track_id=1, class_id=2, registry=registry)
    drive(counter, [40, 60, 80, 140, 160, 180], track_id=2, class_id=7, registry=registry)
    assert counter.state.per_class["car"] == 1
    assert counter.state.per_class["truck"] == 1
    assert counter.state.total == 2


def test_registry_tracks_lifespan_and_births():
    registry = TrackRegistry()
    for frame_idx, y in enumerate([40, 60, 80, 100]):
        registry.update(detections_at(y, track_id=7), frame_idx)
    record = registry.records[7]
    assert record.hits == 4
    assert record.lifespan == 4
    assert registry.births_per_frame[0] == 1
    assert registry.births_per_frame[3] == 0


def test_registry_handles_empty_frames():
    registry = TrackRegistry()
    empty = sv.Detections.empty()
    hits = registry.update(empty, 0)
    assert hits.size == 0
    assert registry.births_per_frame[0] == 0


def test_hysteresis_is_what_suppresses_jitter():
    """The regression this parameter exists for, pinned as a number.

    Same stop-and-go track, same gate: without hysteresis it is counted once per
    jitter; with it, once. This is the congestion over-counting mode.
    """
    jitter = [80, 120, 80, 120, 80, 120, 140, 160, 180]
    naive = VehicleCounter(LINE, min_track_hits=1, class_names=CLASS_NAMES, crossing_threshold=1)
    drive(naive, jitter)
    guarded = VehicleCounter(LINE, min_track_hits=1, class_names=CLASS_NAMES, crossing_threshold=3)
    drive(guarded, jitter)
    assert naive.state.total == 5
    assert guarded.state.total == 1


def test_cooldown_suppresses_repeat_crossings_when_enabled():
    """Off by default -- a real U-turn is a real second crossing."""
    counter = VehicleCounter(
        LINE, min_track_hits=1, class_names=CLASS_NAMES, crossing_threshold=1, cooldown_frames=30
    )
    drive(counter, [80, 120, 160, 120, 80, 40, 80, 120, 160])
    assert counter.state.total == 1
    assert counter.cooled_down >= 1
