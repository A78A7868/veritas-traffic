"""Traffic-C: a corruption suite for traffic video.

The benchmark exists to make one assumption usable: **corruption preserves the
count**. A clip in which 48 vehicles cross the line still has 48 vehicles
crossing after fog is added. That invariance is what turns a handful of
hand-counted clips into unlimited supervision for the Auditor -- every
(corruption, severity) pair is a new sample whose true counting error is known
by construction.

The invariance only holds if every corruption is **photometric or blur-like**:
it may change how a pixel looks, never where it is. No crops, no rotations, no
warps, no temporal resampling. Vehicle trajectories must come through
untouched, and a test asserts the geometric half of this directly.

Severity runs 1-5 in the ImageNet-C tradition. The upper end is capped where
vehicles are degraded but still *visible in principle* -- past that the label
itself becomes ill-defined, which is a stated limitation rather than a thing to
push through.

Corruptions are deterministic: a given (name, severity, seed, frame index)
always yields the same output, so Traffic-C regenerates byte-identically and
need not be stored on disk at all.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

import cv2
import numpy as np


class FrameTransform(Protocol):
    """Anything that maps one BGR frame to another, given its index in the clip."""

    def __call__(self, frame: np.ndarray, frame_idx: int) -> np.ndarray: ...


# --------------------------------------------------------------------------
# severity tables
# --------------------------------------------------------------------------
# One row per severity 1-5. Chosen so severity 3 is visibly degraded but
# comfortably countable by eye, and severity 5 is near the edge of the
# count-invariance assumption.

FOG_BETA = [0.25, 0.5, 0.85, 1.3, 1.9]  # scattering coefficient
RAIN_DENSITY = [220, 500, 950, 1600, 2600]  # streaks per frame
MOTION_BLUR_KERNEL = [5, 9, 15, 23, 33]  # px, odd
# Calibrated against the 1:1 contact sheet (paper/figures/traffic_c_native.jpg).
# The first tuning ran to 0.11 gain, which rendered s4-s5 effectively black.
# Vehicles that are not visible even in principle break count invariance, so the
# ladder was raised twice to keep s5 dark-but-countable.
#
# low_light is the binding constraint on the whole benchmark's severity cap: it
# is the only corruption that destroys information outright rather than
# obscuring it, and gain compounds with whatever exposure the source clip
# already has (the dusk clip's road region sits near 77/255 before any
# corruption). Severity 5 here is deliberately the edge of the assumption, and
# the paper must report it as such rather than treating all seven corruptions as
# equally safe at s5.
LOW_LIGHT_GAIN = [0.75, 0.62, 0.50, 0.40, 0.32]  # multiplicative exposure
NOISE_SIGMA = [6, 12, 20, 32, 48]  # 0-255 scale
# Quality alone barely bites at 1080p -- q8 still looked like q45 on the contact
# sheet. Real CCTV degradation is generational: a stream is transcoded repeatedly
# along the chain, and it is the repeated requantisation that produces visible
# blocking. Severity therefore drives both quality and the number of passes.
JPEG_QUALITY = [38, 26, 17, 10, 5]
JPEG_PASSES = [1, 2, 3, 4, 5]
DOWNSCALE_FACTOR = [0.50, 0.35, 0.24, 0.16, 0.10]


def _check_severity(severity: int) -> int:
    if not 1 <= severity <= 5:
        raise ValueError(f"severity must be 1-5, got {severity}")
    return severity - 1


def _rng(seed: int, frame_idx: int, salt: int) -> np.random.Generator:
    """Per-frame generator. Deterministic, but decorrelated across frames.

    Frame index participates so time-varying corruptions (rain, sensor noise)
    actually vary, while staying reproducible on a re-run.
    """
    return np.random.default_rng((seed * 1_000_003 + frame_idx * 9_176 + salt) % (2**32))


# --------------------------------------------------------------------------
# the corruptions
# --------------------------------------------------------------------------


def fog(frame: np.ndarray, severity: int, seed: int = 0, frame_idx: int = 0) -> np.ndarray:
    """Atmospheric scattering: I = J·t + A·(1-t), with t = exp(-beta·d).

    There is no depth map, so depth is approximated by height in frame. For the
    overpass-mounted cameras this suite targets, the road recedes upward and
    that proxy is close to right; for a side-on camera it would not be. The
    assumption is recorded here because it bounds where Traffic-C is valid.
    """
    idx = _check_severity(severity)
    beta = FOG_BETA[idx]
    h, w = frame.shape[:2]

    depth = np.linspace(1.0, 0.05, h, dtype=np.float32)[:, None]  # far at top
    transmission = np.exp(-beta * depth)
    transmission = np.repeat(transmission, w, axis=1)[:, :, None]

    airlight = 235.0  # bright grey haze
    out = frame.astype(np.float32) * transmission + airlight * (1.0 - transmission)
    return np.clip(out, 0, 255).astype(np.uint8)


def rain(frame: np.ndarray, severity: int, seed: int = 0, frame_idx: int = 0) -> np.ndarray:
    """Falling streaks plus the veiling glare that accompanies heavy rain.

    Streaks are redrawn per frame so rain moves; the vehicles beneath do not.
    """
    idx = _check_severity(severity)
    density = RAIN_DENSITY[idx]
    h, w = frame.shape[:2]
    rng = _rng(seed, frame_idx, salt=11)

    layer = np.zeros((h, w), dtype=np.uint8)
    length = int(12 + 8 * idx)
    slant = int(rng.integers(-6, 7))
    xs = rng.integers(0, w, size=density)
    ys = rng.integers(0, h, size=density)
    for x, y in zip(xs, ys, strict=True):
        cv2.line(layer, (int(x), int(y)), (int(x + slant), int(y + length)), 255, 1)

    layer = cv2.blur(layer, (3, 3))
    alpha = 0.35 + 0.08 * idx
    out = frame.astype(np.float32)
    out = out * (1 - alpha * (layer[:, :, None] / 255.0)) + 255.0 * alpha * (
        layer[:, :, None] / 255.0
    )
    # veiling glare: rain scatters light and flattens contrast
    veil = 0.05 + 0.04 * idx
    out = out * (1 - veil) + 200.0 * veil
    return np.clip(out, 0, 255).astype(np.uint8)


def motion_blur(frame: np.ndarray, severity: int, seed: int = 0, frame_idx: int = 0) -> np.ndarray:
    """Camera shake / long exposure. Horizontal, which is how a pole-mounted
    camera actually moves in wind."""
    idx = _check_severity(severity)
    k = MOTION_BLUR_KERNEL[idx]
    kernel = np.zeros((k, k), dtype=np.float32)
    kernel[k // 2, :] = 1.0 / k
    return cv2.filter2D(frame, -1, kernel)


def low_light(frame: np.ndarray, severity: int, seed: int = 0, frame_idx: int = 0) -> np.ndarray:
    """Dusk to night. Exposure loss and sensor noise are modelled together
    because they arrive together -- a dark frame from a real camera is always
    also a noisy one, and separating them would make the corruption unphysical.
    """
    idx = _check_severity(severity)
    gain = LOW_LIGHT_GAIN[idx]
    rng = _rng(seed, frame_idx, salt=23)

    out = frame.astype(np.float32) * gain
    out = 255.0 * np.power(np.clip(out / 255.0, 0, 1), 1.08)  # slight gamma crush
    shot = rng.normal(0.0, 3.0 + 3.0 * idx, size=frame.shape).astype(np.float32)
    return np.clip(out + shot, 0, 255).astype(np.uint8)


def gaussian_noise(
    frame: np.ndarray, severity: int, seed: int = 0, frame_idx: int = 0
) -> np.ndarray:
    """Sensor noise at fixed exposure. Isolates noise from the brightness loss
    that low_light couples it to."""
    idx = _check_severity(severity)
    rng = _rng(seed, frame_idx, salt=37)
    noise = rng.normal(0.0, NOISE_SIGMA[idx], size=frame.shape).astype(np.float32)
    return np.clip(frame.astype(np.float32) + noise, 0, 255).astype(np.uint8)


def jpeg_compression(
    frame: np.ndarray, severity: int, seed: int = 0, frame_idx: int = 0
) -> np.ndarray:
    """Bitrate starvation -- the most common real degradation on municipal CCTV,
    and the one least represented in the literature.

    Applied generationally: the stream is re-encoded ``JPEG_PASSES[severity]``
    times, which is what a real transcoding chain does and what actually
    produces visible 8x8 blocking. A single pass at low quality does not.
    """
    idx = _check_severity(severity)
    quality = JPEG_QUALITY[idx]
    out = frame
    for _ in range(JPEG_PASSES[idx]):
        ok, buf = cv2.imencode(".jpg", out, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
        if not ok:
            raise RuntimeError("jpeg encode failed")
        out = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    return out


def downscale(frame: np.ndarray, severity: int, seed: int = 0, frame_idx: int = 0) -> np.ndarray:
    """Resolution loss, restored to the original frame size.

    Returning to the original size is what keeps geometry -- and therefore the
    count -- invariant. A genuinely smaller frame would move every box.
    """
    idx = _check_severity(severity)
    factor = DOWNSCALE_FACTOR[idx]
    h, w = frame.shape[:2]
    small = cv2.resize(frame, (max(1, int(w * factor)), max(1, int(h * factor))), cv2.INTER_AREA)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


CORRUPTIONS: dict[str, Callable[..., np.ndarray]] = {
    "fog": fog,
    "rain": rain,
    "motion_blur": motion_blur,
    "low_light": low_light,
    "gaussian_noise": gaussian_noise,
    "jpeg_compression": jpeg_compression,
    "downscale": downscale,
}

SEVERITIES = (1, 2, 3, 4, 5)


@dataclass(frozen=True)
class CorruptionSpec:
    """One cell of the benchmark grid."""

    name: str
    severity: int
    seed: int = 0

    @classmethod
    def parse(cls, raw: str, seed: int = 0) -> CorruptionSpec:
        """Parse the CLI form ``name:severity``, e.g. ``fog:3``."""
        if ":" not in raw:
            raise ValueError(f"corruption must be 'name:severity', got {raw!r}")
        name, _, sev = raw.partition(":")
        name = name.strip()
        if name not in CORRUPTIONS:
            raise ValueError(f"unknown corruption {name!r}; known: {sorted(CORRUPTIONS)}")
        try:
            severity = int(sev)
        except ValueError as exc:
            raise ValueError(f"severity must be an integer, got {sev!r}") from exc
        _check_severity(severity)
        return cls(name=name, severity=severity, seed=seed)

    @property
    def slug(self) -> str:
        return f"{self.name}_s{self.severity}"

    def transform(self) -> FrameTransform:
        """Bind this spec into a frame transform the pipeline can apply in-line."""
        fn = CORRUPTIONS[self.name]
        severity, seed = self.severity, self.seed

        def _apply(frame: np.ndarray, frame_idx: int) -> np.ndarray:
            return fn(frame, severity=severity, seed=seed, frame_idx=frame_idx)

        return _apply


def grid(
    names: list[str] | None = None, severities: tuple[int, ...] = SEVERITIES, seed: int = 0
) -> list[CorruptionSpec]:
    """The full benchmark grid: every corruption at every severity."""
    names = names or sorted(CORRUPTIONS)
    return [CorruptionSpec(n, s, seed) for n in names for s in severities]
