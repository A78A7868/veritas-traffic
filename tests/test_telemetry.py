"""Telemetry features must measure what they claim.

A feature matrix full of plausible-looking numbers that do not track the thing
they are named after would produce an Auditor that fits noise. These tests pin
each family to a corruption it should respond to, in the direction it should
respond.
"""

from __future__ import annotations

import numpy as np
import pytest
import supervision as sv

from veritas.corrupt import CORRUPTIONS
from veritas.telemetry import (
    FEATURE_NAMES,
    IMAGE_FEATURES,
    LINE_FEATURES,
    TRACKING_FEATURES,
    TelemetryAccumulator,
    _max_iou,
    confidence_entropy,
    image_features,
)


@pytest.fixture
def frame() -> np.ndarray:
    rng = np.random.default_rng(0)
    img = np.zeros((240, 320, 3), np.uint8)
    img[:, :] = np.linspace(200, 120, 240, dtype=np.uint8)[:, None, None]
    img[120:, :] = 70
    import cv2

    for x in range(10, 320, 54):
        cv2.rectangle(img, (x, 150), (x + 34, 182), (180, 170, 200), -1)
    for x in range(0, 320, 40):
        cv2.line(img, (x, 210), (x + 20, 210), (235, 235, 235), 3)
    return np.clip(img.astype(float) + rng.normal(0, 3, img.shape), 0, 255).astype(np.uint8)


def test_feature_names_are_unique_and_split_cleanly():
    assert len(FEATURE_NAMES) == len(set(FEATURE_NAMES)) == 28
    assert set(TRACKING_FEATURES).isdisjoint(IMAGE_FEATURES)
    assert set(LINE_FEATURES).isdisjoint(TRACKING_FEATURES + IMAGE_FEATURES)


def test_blur_reduces_sharpness(frame):
    clean = image_features(frame)
    for name in ("motion_blur", "downscale", "fog"):
        blurred = image_features(CORRUPTIONS[name](frame, severity=5))
        assert blurred["laplacian_var"] < clean["laplacian_var"], name


def test_resolution_loss_removes_edges(frame):
    """Edge density tracks blur only for corruptions that remove detail outright.

    It is NOT a general sharpness measure, and the test says so rather than
    asserting something convenient: Canny runs at fixed thresholds, so motion
    blur leaves edge density flat (smoothing removes grain as fast as it softens
    edges) and JPEG blocking and sensor noise both *raise* it by manufacturing
    spurious edges. Only outright resolution loss drives it down reliably.
    """
    clean = image_features(frame)
    assert image_features(CORRUPTIONS["downscale"](frame, severity=5))["edge_density"] < (
        clean["edge_density"]
    )
    for name in ("gaussian_noise", "jpeg_compression"):
        assert image_features(CORRUPTIONS[name](frame, severity=5))["edge_density"] > (
            clean["edge_density"]
        ), name


def test_sharpness_alone_cannot_order_degradation(frame):
    """The case for a multivariate Auditor over a single quality score.

    Laplacian variance moves in opposite directions for the two degradation
    families: blur suppresses it, noise inflates it far above clean. Read alone
    it is ambiguous -- a very high value means either a pristine frame or a
    ruined one. Paired with the noise estimate it disambiguates, which is
    precisely why the Auditor takes a vector rather than a score.
    """
    clean = image_features(frame)
    blurred = image_features(CORRUPTIONS["motion_blur"](frame, severity=5))
    noisy = image_features(CORRUPTIONS["gaussian_noise"](frame, severity=5))

    assert blurred["laplacian_var"] < clean["laplacian_var"] < noisy["laplacian_var"]
    # the noise estimate breaks the tie the sharpness reading cannot
    assert noisy["noise_sigma"] > clean["noise_sigma"] > blurred["noise_sigma"]


def test_noise_raises_the_noise_estimate(frame):
    clean = image_features(frame)
    noisy = image_features(CORRUPTIONS["gaussian_noise"](frame, severity=5))
    assert noisy["noise_sigma"] > clean["noise_sigma"] * 2


def test_low_light_darkens(frame):
    clean = image_features(frame)
    dark = image_features(CORRUPTIONS["low_light"](frame, severity=5))
    assert dark["mean_luminance"] < clean["mean_luminance"]


def test_fog_flattens_contrast(frame):
    clean = image_features(frame)
    foggy = image_features(CORRUPTIONS["fog"](frame, severity=5))
    assert foggy["rms_contrast"] < clean["rms_contrast"]


def test_fog_and_low_light_are_distinguishable(frame):
    """Both desaturate; they must separate in luminance, or the Auditor cannot
    tell a bright haze from a dark night."""
    foggy = image_features(CORRUPTIONS["fog"](frame, severity=4))
    dark = image_features(CORRUPTIONS["low_light"](frame, severity=4))
    assert foggy["mean_luminance"] > dark["mean_luminance"]


def test_image_features_are_always_finite(frame):
    for name in sorted(CORRUPTIONS):
        for severity in (1, 5):
            row = image_features(CORRUPTIONS[name](frame, severity=severity))
            assert all(np.isfinite(v) for v in row.values()), name
    assert all(np.isfinite(v) for v in image_features(np.zeros_like(frame)).values())


def test_confidence_entropy_ordering():
    peaked = np.full(200, 0.95, dtype=np.float32)
    spread = np.linspace(0.05, 0.95, 200, dtype=np.float32)
    assert confidence_entropy(spread) > confidence_entropy(peaked)
    assert confidence_entropy(np.array([], dtype=np.float32)) == 0.0


def test_max_iou():
    a = np.array([[0.0, 0.0, 10.0, 10.0]])
    assert _max_iou(a, a)[0] == pytest.approx(1.0)
    far = np.array([[100.0, 100.0, 110.0, 110.0]])
    assert _max_iou(a, far)[0] == pytest.approx(0.0)
    assert _max_iou(a, np.zeros((0, 4)))[0] == 0.0


def detections(n: int, start_id: int = 1, conf: float = 0.9) -> sv.Detections:
    if n == 0:
        return sv.Detections.empty()
    xy = np.stack([np.arange(n) * 20.0, np.full(n, 50.0)], axis=1)
    return sv.Detections(
        xyxy=np.concatenate([xy, xy + 18.0], axis=1),
        confidence=np.full(n, conf, dtype=np.float32),
        class_id=np.full(n, 2),
        tracker_id=np.arange(start_id, start_id + n),
    )


def test_accumulator_emits_one_row_per_window(frame):
    acc = TelemetryAccumulator(window_frames=10, frame_area=240 * 320)
    for i in range(30):
        det = detections(3)
        acc.update(frame, det, np.full(3, 5), i)
    assert len(acc.rows) == 3
    for row in acc.rows:
        assert set(FEATURE_NAMES).issubset(row)
        assert all(np.isfinite(row[name]) for name in FEATURE_NAMES)


def test_accumulator_windows_are_frame_aligned(frame):
    """Alignment across corruptions is what makes per-window drift well defined."""
    acc = TelemetryAccumulator(window_frames=10, frame_area=240 * 320)
    for i in range(20):
        acc.update(frame, detections(2), np.full(2, 5), i)
    assert [(r["window_start"], r["window_end"]) for r in acc.rows] == [(0, 9), (10, 19)]


def test_churning_tracks_raise_birth_rate(frame):
    """A tracker issuing a fresh id every frame is the degradation signature."""
    stable = TelemetryAccumulator(window_frames=10, frame_area=240 * 320)
    churn = TelemetryAccumulator(window_frames=10, frame_area=240 * 320)
    for i in range(10):
        stable.update(frame, detections(3, start_id=1), np.full(3, 9), i)
        churn.update(frame, detections(3, start_id=1 + 3 * i), np.full(3, 1), i)
    assert churn.rows[0]["track_births"] > stable.rows[0]["track_births"]
    assert churn.rows[0]["short_track_frac"] > stable.rows[0]["short_track_frac"]


def test_empty_frames_do_not_produce_nans(frame):
    acc = TelemetryAccumulator(window_frames=5, frame_area=240 * 320)
    for i in range(10):
        acc.update(frame, detections(0), np.zeros(0), i)
    assert len(acc.rows) == 2
    for row in acc.rows:
        assert all(np.isfinite(row[name]) for name in FEATURE_NAMES)
        assert row["track_count"] == 0


def _box_at(bottom_y: float, tid: int = 1) -> sv.Detections:
    return sv.Detections(
        xyxy=np.array([[100.0, bottom_y - 20.0, 130.0, bottom_y]]),
        confidence=np.array([0.9], dtype=np.float32),
        class_id=np.array([2]),
        tracker_id=np.array([tid]),
    )


def test_line_features_are_zero_without_a_line(frame):
    acc = TelemetryAccumulator(window_frames=10, frame_area=240 * 320)
    for i in range(10):
        acc.update(frame, _box_at(120.0 + (-1) ** i * 2), np.array([9]), i)
    assert all(acc.rows[0][name] == 0.0 for name in LINE_FEATURES)


def test_jitter_on_the_line_raises_flips_and_jitter(frame):
    """The fog over-count mechanism: an anchor oscillating across the line."""
    from veritas.config import LineSpec

    line = LineSpec(x1=0, y1=120, x2=320, y2=120)
    jitter = TelemetryAccumulator(window_frames=10, frame_area=240 * 320, line=line)
    steady = TelemetryAccumulator(window_frames=10, frame_area=240 * 320, line=line)
    for i in range(10):
        jitter.update(frame, _box_at(120.0 + (-1) ** i * 3), np.array([9]), i)
        steady.update(frame, _box_at(60.0 + i), np.array([9]), i)
    j, s = jitter.rows[0], steady.rows[0]
    assert j["line_side_flips"] > 0.5
    assert j["line_band_frac"] == 1.0
    assert j["line_band_jitter"] > 0
    assert s["line_side_flips"] == 0
    assert s["line_band_frac"] == 0
