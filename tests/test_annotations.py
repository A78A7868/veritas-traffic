"""Annotation-derived crossings: the ground truth for UA-DETRAC scenes."""

from __future__ import annotations

import pytest

from veritas.annotations import (
    parse_detrac_xml,
    per_window_counts,
    sweep_horizontal_lines,
    true_crossings,
)
from veritas.config import LineSpec


def _xml(tracks: dict[int, list[tuple[int, float]]], weather: str = "rainy") -> str:
    """tracks: id -> [(frame_num_1based, bottom_y)], boxes 40x20 at x=100."""
    frames: dict[int, list[str]] = {}
    for tid, rows in tracks.items():
        for num, bottom in rows:
            frames.setdefault(num, []).append(
                f'<target id="{tid}"><box left="100" top="{bottom - 20}" width="40" '
                f'height="20"/><attribute vehicle_type="car"/></target>'
            )
    body = "".join(
        f'<frame density="1" num="{n}"><target_list>{"".join(t)}</target_list></frame>'
        for n, t in sorted(frames.items())
    )
    return (
        f'<sequence name="MVI_TEST"><sequence_attribute camera_state="stable" '
        f'sence_weather="{weather}"/>{body}</sequence>'
    )


@pytest.fixture
def xml_path(tmp_path):
    tracks = {
        1: [(n, 50 + 10 * n) for n in range(1, 21)],  # moves down through y=150 at n=10
        2: [(n, 300 - 10 * n) for n in range(1, 21)],  # moves up through y=150 at n=15
        3: [(n, 80.0) for n in range(1, 21)],  # parked above the line
        # jitters across the line repeatedly: must count once, not per flip
        4: [(n, 150 + (5 if n % 2 else -5)) for n in range(1, 21)],
    }
    path = tmp_path / "MVI_TEST.xml"
    path.write_text(_xml(tracks))
    return path


LINE = LineSpec(x1=0, y1=150, x2=960, y2=150, in_label="down", out_label="up")


def test_parse_reads_tracks_weather_and_frames(xml_path):
    seq = parse_detrac_xml(xml_path)
    assert seq.name == "MVI_TEST"
    assert seq.weather == "rainy"
    assert seq.frames == 20
    assert set(seq.tracks) == {1, 2, 3, 4}
    assert seq.tracks[1][0, 0] == 0  # frame num 1 -> clip frame 0


def test_each_crossing_vehicle_counts_once_in_its_direction(xml_path):
    crossings = true_crossings(parse_detrac_xml(xml_path), LINE)
    by_track = {c.track_id: c for c in crossings}
    assert set(by_track) == {1, 2, 4}
    assert by_track[1].direction == "down"
    assert by_track[2].direction == "up"
    assert by_track[1].frame_idx == 10  # bottom 160 on num 11 -> frame 10


def test_line_segment_bounds_are_respected(xml_path):
    """A short line on the far side of the frame sees none of these vehicles."""
    far = LineSpec(x1=500, y1=150, x2=960, y2=150)
    assert true_crossings(parse_detrac_xml(xml_path), far) == []


def test_max_frames_truncates_like_the_fetched_clip(xml_path):
    seq = parse_detrac_xml(xml_path, max_frames=12)
    ids = {c.track_id for c in true_crossings(seq, LINE)}
    assert ids == {1, 4}  # track 2 crosses at frame 15, after the cut


def test_sweep_finds_where_traffic_passes(xml_path):
    sweep = sweep_horizontal_lines(parse_detrac_xml(xml_path), 960, [10, 150, 400])
    assert sweep[150] == 3
    assert sweep[10] == 0 and sweep[400] == 0


def test_per_window_counts_are_frame_aligned():
    assert per_window_counts([0, 4, 5, 9, 10], window_frames=5) == [2, 2, 1]
    assert per_window_counts([0, 30], window_frames=5, n_windows=3) == [1, 0, 0]
    assert per_window_counts([], window_frames=5) == []
    with pytest.raises(ValueError):
        per_window_counts([1], window_frames=0)
