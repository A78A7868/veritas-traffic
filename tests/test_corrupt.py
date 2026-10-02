"""Traffic-C properties.

The benchmark's whole value rests on count invariance, which rests in turn on
every corruption being photometric or blur-like. These tests protect that: if a
corruption ever starts moving pixels, the free supervision it provides becomes
silently wrong labels, which is the worst failure this project could have.
"""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from veritas.corrupt import CORRUPTIONS, SEVERITIES, CorruptionSpec, grid

NAMES = sorted(CORRUPTIONS)


@pytest.fixture
def frame() -> np.ndarray:
    """A structured stand-in for a video frame: a gradient sky, a road band,
    vehicle-sized blocks, lane markings, and mild sensor grain.

    Structure matters. An earlier version of this fixture was pure random noise,
    and ``downscale`` appeared non-monotone on it -- once every high frequency
    has been destroyed, further downscaling just converges to the local mean and
    the distance from the original plateaus. Real frames have structure to lose,
    so the fixture must too.
    """
    rng = np.random.default_rng(0)
    img = np.zeros((240, 320, 3), np.uint8)
    img[:, :] = np.linspace(200, 120, 240, dtype=np.uint8)[:, None, None]  # sky gradient
    img[120:, :] = 70  # road
    for x in range(10, 320, 54):  # vehicles
        cv2.rectangle(img, (x, 150), (x + 34, 182), (180, 180, 190), -1)
        cv2.rectangle(img, (x + 4, 156), (x + 30, 170), (90, 95, 110), -1)
    for x in range(0, 320, 40):  # lane markings
        cv2.line(img, (x, 210), (x + 20, 210), (235, 235, 235), 3)
    grain = rng.normal(0, 4, img.shape)
    return np.clip(img.astype(float) + grain, 0, 255).astype(np.uint8)


# A 16px square -- roughly a mid-distance vehicle. Size matters: a single-pixel
# impulse is displaced ~1.8px by JPEG's 8x8 block quantisation and by resize
# rounding, which says nothing about whether vehicles move. At vehicle scale
# those artefacts cancel and every corruption holds the centroid to <0.3px.
MARKER_SIZE = 16
MARKER_XY = (159.5, 119.5)  # centre of the square below


def marker_position_after(name: str, severity: int, seed: int = 7) -> tuple[float, float]:
    """Where a point marker's energy ends up after a corruption.

    Two frames are corrupted with identical seed and frame index: one blank, one
    carrying a single bright pixel. Differencing them cancels everything the
    corruption adds on its own -- fog's gradient, rain's streaks, sensor noise --
    and leaves only the marker's own response. Its centroid is then the exact
    answer to "did anything move?".

    This replaces phase correlation, which cannot localise a frame blurred by a
    33px kernel and reported spurious 10px shifts for motion_blur. The impulse
    response of that same kernel is centred to the floating-point digit.
    """
    fn = CORRUPTIONS[name]
    h, w = 240, 320
    blank = np.zeros((h, w, 3), np.uint8)
    marked = blank.copy()
    r = MARKER_SIZE // 2
    marked[120 - r : 120 + r, 160 - r : 160 + r] = 255

    a = fn(blank, severity=severity, seed=seed, frame_idx=0).astype(np.float64)
    b = fn(marked, severity=severity, seed=seed, frame_idx=0).astype(np.float64)
    energy = np.abs(b - a).mean(axis=2)
    total = energy.sum()
    assert total > 0, f"{name} erased the marker entirely"
    ys, xs = np.mgrid[0:h, 0:w]
    return float((energy * xs).sum() / total), float((energy * ys).sum() / total)


@pytest.mark.parametrize("name", NAMES)
def test_shape_and_dtype_preserved(frame, name):
    out = CORRUPTIONS[name](frame, severity=3)
    assert out.shape == frame.shape
    assert out.dtype == np.uint8


@pytest.mark.parametrize("name", NAMES)
def test_geometry_preserved(frame, name):
    """Nothing may move. Checked at the harshest severity, where any geometric
    leak would be largest -- this is the assumption the whole benchmark rests on."""
    x, y = marker_position_after(name, severity=5)
    assert abs(x - MARKER_XY[0]) < 0.5, f"{name} moved the marker to x={x:.2f}"
    assert abs(y - MARKER_XY[1]) < 0.5, f"{name} moved the marker to y={y:.2f}"


@pytest.mark.parametrize("name", NAMES)
def test_deterministic_given_seed(frame, name):
    a = CORRUPTIONS[name](frame, severity=4, seed=42, frame_idx=9)
    b = CORRUPTIONS[name](frame, severity=4, seed=42, frame_idx=9)
    assert np.array_equal(a, b)


@pytest.mark.parametrize("name", ["rain", "low_light", "gaussian_noise"])
def test_stochastic_corruptions_vary_across_frames(frame, name):
    """Rain must fall and noise must flicker; a static pattern would be a
    watermark, not a corruption."""
    a = CORRUPTIONS[name](frame, severity=4, seed=42, frame_idx=0)
    b = CORRUPTIONS[name](frame, severity=4, seed=42, frame_idx=1)
    assert not np.array_equal(a, b)


@pytest.mark.parametrize("name", NAMES)
def test_severity_is_monotone(frame, name):
    """Severity must mean something: departure from the clean frame grows."""
    distances = [
        float(np.abs(CORRUPTIONS[name](frame, severity=s, seed=3).astype(float) - frame).mean())
        for s in SEVERITIES
    ]
    assert distances == sorted(distances), distances
    assert distances[-1] > distances[0]


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("severity", [0, 6, -1])
def test_severity_bounds_are_enforced(frame, name, severity):
    with pytest.raises(ValueError):
        CORRUPTIONS[name](frame, severity=severity)


def test_spec_parsing_and_slug():
    spec = CorruptionSpec.parse("motion_blur:4", seed=5)
    assert (spec.name, spec.severity, spec.seed) == ("motion_blur", 4, 5)
    assert spec.slug == "motion_blur_s4"


@pytest.mark.parametrize("raw", ["fog", "fog:9", "nosuch:2", "fog:x"])
def test_spec_parsing_rejects_bad_input(raw):
    with pytest.raises(ValueError):
        CorruptionSpec.parse(raw)


def test_transform_matches_direct_call(frame):
    spec = CorruptionSpec("fog", 2, seed=1)
    assert np.array_equal(spec.transform()(frame, 0), CORRUPTIONS["fog"](frame, 2, 1, 0))


def test_grid_is_the_full_benchmark():
    cells = grid()
    assert len(cells) == len(CORRUPTIONS) * len(SEVERITIES) == 35
    assert len({c.slug for c in cells}) == 35
