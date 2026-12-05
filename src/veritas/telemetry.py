"""Per-window telemetry: the Auditor's input.

The premise under test is that counting error is predictable from what the
pipeline can observe about itself, with no ground truth and no human label. This
module defines "what the pipeline can observe about itself" concretely, as a
fixed vector computed over a sliding time window.

Two families, kept separate on purpose so the ablation can say which one carries
the signal:

**Tracking stability** -- how coherent is tracking right now? Track lifespans,
birth rate, the fraction of tracks too short to be confirmed, confidence
distribution and its entropy, box-area statistics, and frame-to-frame IoU
coherence. Phase 2 showed two crude members of this family reaching rho ~ 0.55
against counting error in the regime that matters, so the family is known to
carry signal; the question is how much more a full vector carries.

**Image quality** -- how degraded is the picture right now? Blur, contrast,
luminance, estimated noise, edge density, colourfulness, and inter-frame change
energy. Phase 2 measured none of these, so this family is entirely new evidence.

Everything here must be cheap. The Auditor is supposed to run alongside
detection on an edge device, so a feature that costs a second forward pass is
not a feature. Image statistics are therefore computed on a subsample of frames
and on a downscaled copy.

Deliberately absent: anything derived from the counts themselves. Feeding the
count into a predictor of count error would be circular, and in the collapse
regime it would be the tautology Phase 2 had to discount.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import cv2
import numpy as np
import supervision as sv

if TYPE_CHECKING:
    from .config import LineSpec

# Feature names, in the order they appear in a row. Fixed so the matrix columns
# stay stable across harvests.
TRACKING_FEATURES = [
    "track_count",
    "track_births",
    "birth_rate",
    "mean_lifespan",
    "std_lifespan",
    "short_track_frac",
    "mean_hits",
    "det_per_frame",
    "det_per_frame_std",
    "gated_frac",
    "mean_conf",
    "std_conf",
    "min_conf",
    "conf_entropy",
    "mean_box_area",
    "std_box_area",
    "iou_coherence",
]

IMAGE_FEATURES = [
    "laplacian_var",
    "rms_contrast",
    "mean_luminance",
    "noise_sigma",
    "edge_density",
    "colourfulness",
    "frame_change",
]

# Line-proximity family. Added after Phase 4 showed fog is the one corruption
# the Auditor cannot transfer to: it is the only one that drives *over*-counting,
# and it does so through box instability at the line itself, not through track
# churn. These features look only at the band around the counting line, where
# a jittering anchor turns into a spurious crossing. They need the line, so
# they are zero when the accumulator is built without one.
LINE_FEATURES = [
    "line_band_frac",
    "line_band_jitter",
    "line_side_flips",
    "line_band_short_frac",
]

FEATURE_NAMES = TRACKING_FEATURES + IMAGE_FEATURES + LINE_FEATURES


def _safe(value: float) -> float:
    """NaN and inf are poison in a feature matrix; empty windows are normal."""
    return float(value) if np.isfinite(value) else 0.0


def confidence_entropy(confidences: np.ndarray, bins: int = 10) -> float:
    """Shannon entropy of the confidence histogram, in nats.

    A healthy scene has most detections confident and a thin tail. Degradation
    flattens the distribution before it kills it, so entropy tends to move
    earlier than mean confidence does.
    """
    if confidences.size == 0:
        return 0.0
    hist, _ = np.histogram(confidences, bins=bins, range=(0.0, 1.0))
    total = hist.sum()
    if total == 0:
        return 0.0
    p = hist[hist > 0] / total
    return _safe(-(p * np.log(p)).sum())


def image_features(frame: np.ndarray, max_width: int = 640) -> dict[str, float]:
    """Cheap no-reference image-quality statistics on a downscaled grey copy."""
    h, w = frame.shape[:2]
    if w > max_width:
        scale = max_width / w
        frame = cv2.resize(frame, (max_width, max(1, int(h * scale))), interpolation=cv2.INTER_AREA)

    grey = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    greyf = grey.astype(np.float32)
    laplacian = cv2.Laplacian(greyf, cv2.CV_32F)

    # Immerkaer's noise estimate: convolve with a kernel that cancels smooth
    # content, so what remains is dominated by sensor noise rather than edges.
    kernel = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], dtype=np.float32)
    residual = cv2.filter2D(greyf, cv2.CV_32F, kernel)
    noise_sigma = float(np.abs(residual).mean()) * np.sqrt(np.pi / 2) / 6.0

    edges = cv2.Canny(grey, 60, 160)
    # Hasler-Susstrunk colourfulness: fog and low light both desaturate, but in
    # different directions in luminance, so the pair separates them.
    b, g, r = (frame[:, :, i].astype(np.float32) for i in range(3))
    rg, yb = r - g, 0.5 * (r + g) - b
    colourfulness = float(
        np.sqrt(rg.std() ** 2 + yb.std() ** 2) + 0.3 * np.sqrt(rg.mean() ** 2 + yb.mean() ** 2)
    )

    return {
        "laplacian_var": _safe(laplacian.var()),
        "rms_contrast": _safe(greyf.std()),
        "mean_luminance": _safe(greyf.mean()),
        "noise_sigma": _safe(noise_sigma),
        "edge_density": _safe(edges.mean() / 255.0),
        "colourfulness": _safe(colourfulness),
        "frame_change": 0.0,  # filled in by the accumulator, which sees two frames
    }


def _max_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """For each box in `a`, its best IoU against any box in `b`."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros(len(a), dtype=np.float32)
    ax1, ay1, ax2, ay2 = (a[:, i][:, None] for i in range(4))
    bx1, by1, bx2, by2 = (b[:, i][None, :] for i in range(4))
    iw = np.clip(np.minimum(ax2, bx2) - np.maximum(ax1, bx1), 0, None)
    ih = np.clip(np.minimum(ay2, by2) - np.maximum(ay1, by1), 0, None)
    inter = iw * ih
    area_a = ((ax2 - ax1) * (ay2 - ay1)).clip(min=1e-6)
    area_b = ((bx2 - bx1) * (by2 - by1)).clip(min=1e-6)
    return (inter / (area_a + area_b - inter)).max(axis=1).astype(np.float32)


@dataclass
class _WindowBuffer:
    """Raw material for one window, accumulated frame by frame."""

    start_frame: int
    det_counts: list[int] = field(default_factory=list)
    confidences: list[float] = field(default_factory=list)
    areas: list[float] = field(default_factory=list)
    track_ids: set[int] = field(default_factory=set)
    births: int = 0
    gated: int = 0
    total_dets: int = 0
    hits: list[int] = field(default_factory=list)
    ious: list[float] = field(default_factory=list)
    image_rows: list[dict[str, float]] = field(default_factory=list)
    band_dets: int = 0
    band_short: int = 0
    band_jitter: list[float] = field(default_factory=list)
    side_flips: int = 0


class TelemetryAccumulator:
    """Consumes the pipeline's per-frame output; emits one feature row per window.

    Window boundaries are frame-aligned rather than time-aligned so that the
    same window index refers to the same frames across every corruption of a
    clip. That alignment is what makes per-window drift labels well defined.
    """

    def __init__(
        self,
        window_frames: int,
        frame_area: int,
        min_track_hits: int = 3,
        image_every: int = 5,
        line: LineSpec | None = None,
        band_frac: float = 0.05,
    ):
        self.window_frames = max(1, window_frames)
        self.frame_area = max(1, frame_area)
        self.min_track_hits = min_track_hits
        self.image_every = max(1, image_every)
        self.rows: list[dict[str, float]] = []
        self._buffer = _WindowBuffer(start_frame=0)
        self._prev_xyxy: np.ndarray | None = None
        self._prev_grey: np.ndarray | None = None
        self._seen_tracks: set[int] = set()
        self.line = line
        self.band_frac = band_frac
        self._last_dist: dict[int, float] = {}

    def update(
        self,
        frame: np.ndarray,
        detections: sv.Detections,
        hits: np.ndarray,
        frame_idx: int,
    ) -> None:
        buf = self._buffer
        n = len(detections)
        buf.det_counts.append(n)
        buf.total_dets += n

        if n:
            if detections.confidence is not None:
                buf.confidences.extend(float(c) for c in detections.confidence)
            buf.areas.extend(float(a) / self.frame_area for a in detections.area)
            if detections.tracker_id is not None:
                for i in range(n):
                    tid = detections.tracker_id[i]
                    if tid is None:
                        continue
                    tid = int(tid)
                    buf.track_ids.add(tid)
                    if tid not in self._seen_tracks:
                        self._seen_tracks.add(tid)
                        buf.births += 1
            buf.hits.extend(int(h) for h in hits)
            buf.gated += int((hits < self.min_track_hits).sum())

            if self._prev_xyxy is not None and len(self._prev_xyxy):
                buf.ious.extend(_max_iou(detections.xyxy, self._prev_xyxy).tolist())
            self._prev_xyxy = detections.xyxy.copy()
        else:
            self._prev_xyxy = None

        if self.line is not None and n and detections.tracker_id is not None:
            self._update_line(detections, hits, frame.shape[:2])

        if frame_idx % self.image_every == 0:
            row = image_features(frame)
            grey = cv2.cvtColor(
                cv2.resize(frame, (160, 90), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY
            ).astype(np.float32)
            if self._prev_grey is not None:
                row["frame_change"] = _safe(np.abs(grey - self._prev_grey).mean())
            self._prev_grey = grey
            buf.image_rows.append(row)

        if frame_idx - buf.start_frame + 1 >= self.window_frames:
            self.flush(frame_idx)

    def _update_line(
        self, detections: sv.Detections, hits: np.ndarray, shape: tuple[int, int]
    ) -> None:
        """Track anchors near the counting line.

        Distance is the signed perpendicular distance of the bottom-centre anchor
        to the line, normalised by frame height so the band means the same thing
        at 540p and 4K.
        """
        buf = self._buffer
        line = self.line
        h = max(1, shape[0])
        x1, y1, x2, y2 = float(line.x1), float(line.y1), float(line.x2), float(line.y2)
        length = max(1e-6, float(np.hypot(x2 - x1, y2 - y1)))
        ax = (detections.xyxy[:, 0] + detections.xyxy[:, 2]) / 2.0
        ay = detections.xyxy[:, 3]
        dist = ((x2 - x1) * (ay - y1) - (y2 - y1) * (ax - x1)) / length / h
        in_band = np.abs(dist) < self.band_frac
        buf.band_dets += int(in_band.sum())
        buf.band_short += int((in_band & (hits < self.min_track_hits)).sum())
        for i in range(len(detections)):
            tid = detections.tracker_id[i]
            if tid is None:
                continue
            tid = int(tid)
            d = float(dist[i])
            prev = self._last_dist.get(tid)
            if prev is not None and in_band[i]:
                buf.band_jitter.append(abs(d - prev))
                if np.sign(d) != np.sign(prev) and d != 0 and prev != 0:
                    buf.side_flips += 1
            self._last_dist[tid] = d

    def flush(self, last_frame: int) -> None:
        """Close the current window and start a new one."""
        buf = self._buffer
        if not buf.det_counts:
            return
        self.rows.append(self._finalise(buf, last_frame))
        self._buffer = _WindowBuffer(start_frame=last_frame + 1)

    def _finalise(self, buf: _WindowBuffer, last_frame: int) -> dict[str, float]:
        conf = np.asarray(buf.confidences, dtype=np.float32)
        areas = np.asarray(buf.areas, dtype=np.float32)
        hits = np.asarray(buf.hits, dtype=np.float32)
        dets = np.asarray(buf.det_counts, dtype=np.float32)
        ious = np.asarray(buf.ious, dtype=np.float32)
        track_count = len(buf.track_ids)

        # Lifespan within the window is bounded by the window itself, so it is
        # measured as detections-per-track rather than first-to-last frame --
        # the latter would saturate for any track spanning the whole window.
        per_track = buf.total_dets / track_count if track_count else 0.0

        row: dict[str, float] = {
            "window_start": float(buf.start_frame),
            "window_end": float(last_frame),
            "track_count": float(track_count),
            "track_births": float(buf.births),
            "birth_rate": _safe(buf.births / track_count) if track_count else 0.0,
            "mean_lifespan": _safe(per_track),
            "std_lifespan": _safe(hits.std()) if hits.size else 0.0,
            "short_track_frac": _safe((hits < self.min_track_hits).mean()) if hits.size else 0.0,
            "mean_hits": _safe(hits.mean()) if hits.size else 0.0,
            "det_per_frame": _safe(dets.mean()) if dets.size else 0.0,
            "det_per_frame_std": _safe(dets.std()) if dets.size else 0.0,
            "gated_frac": _safe(buf.gated / buf.total_dets) if buf.total_dets else 0.0,
            "mean_conf": _safe(conf.mean()) if conf.size else 0.0,
            "std_conf": _safe(conf.std()) if conf.size else 0.0,
            "min_conf": _safe(conf.min()) if conf.size else 0.0,
            "conf_entropy": confidence_entropy(conf),
            "mean_box_area": _safe(areas.mean()) if areas.size else 0.0,
            "std_box_area": _safe(areas.std()) if areas.size else 0.0,
            "iou_coherence": _safe(ious.mean()) if ious.size else 0.0,
        }
        jitter = np.asarray(buf.band_jitter, dtype=np.float32)
        row["line_band_frac"] = _safe(buf.band_dets / buf.total_dets) if buf.total_dets else 0.0
        row["line_band_jitter"] = _safe(jitter.mean()) if jitter.size else 0.0
        frames = max(1, len(buf.det_counts))
        row["line_side_flips"] = _safe(buf.side_flips / frames)
        row["line_band_short_frac"] = (
            _safe(buf.band_short / buf.band_dets) if buf.band_dets else 0.0
        )
        for name in IMAGE_FEATURES:
            vals = [r[name] for r in buf.image_rows] or [0.0]
            row[name] = _safe(float(np.mean(vals)))
        return row
