"""YOLOv11 detection + tracking behind one object.

Both trackers the paper uses (ByteTrack, BoT-SORT) are driven through
Ultralytics' ``model.track(persist=True)``, so switching tracker is a config
change rather than a second code path. Results are converted to
``supervision.Detections`` immediately -- everything downstream speaks that one
type, including the telemetry and counting stages.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import supervision as sv

from .config import RunConfig

_TRACKER_YAML = {"bytetrack": "bytetrack.yaml", "botsort": "botsort.yaml"}


def select_device(requested: str | None = None) -> str:
    """Pick the best available device. Apple Silicon first, then CUDA, then CPU."""
    import torch

    if requested:
        return requested
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


@dataclass
class FrameResult:
    """One frame's detections plus the raw inference cost, which the FPS table needs."""

    detections: sv.Detections
    inference_ms: float


class Detector:
    """Thin, stateful wrapper. Stateful because tracking needs frame-to-frame memory."""

    def __init__(self, cfg: RunConfig):
        from ultralytics import YOLO

        self.cfg = cfg
        self.device = select_device(cfg.device)
        self.model = YOLO(cfg.model)
        self._tracker_yaml = _TRACKER_YAML[cfg.tracker]
        # Ultralytics renamed `half` to `quantize`; pass nothing unless asked, so
        # the common path stays warning-free on either version.
        self._precision: dict = {"half": True} if cfg.half else {}
        self.names: dict[int, str] = dict(self.model.names)

    def reset(self) -> None:
        """Drop tracker state. Must be called between clips or IDs leak across videos."""
        predictor = getattr(self.model, "predictor", None)
        trackers = getattr(predictor, "trackers", None) if predictor else None
        if trackers:
            for t in trackers:
                t.reset()

    def track(self, frame: np.ndarray) -> FrameResult:
        """Detect and track one frame (BGR)."""
        results = self.model.track(
            frame,
            persist=True,
            tracker=self._tracker_yaml,
            classes=self.cfg.classes,
            conf=self.cfg.conf,
            iou=self.cfg.iou,
            imgsz=self.cfg.imgsz,
            device=self.device,
            verbose=False,
            **self._precision,
        )
        result = results[0]
        detections = sv.Detections.from_ultralytics(result)
        # Ultralytics reports preprocess/inference/postprocess in ms.
        speed = getattr(result, "speed", None) or {}
        inference_ms = float(sum(v for v in speed.values() if isinstance(v, (int, float))))
        return FrameResult(detections=detections, inference_ms=inference_ms)

    def detect(self, frame: np.ndarray) -> FrameResult:
        """Detection only, no tracker state. Used by the image-quality telemetry path."""
        results = self.model.predict(
            frame,
            classes=self.cfg.classes,
            conf=self.cfg.conf,
            iou=self.cfg.iou,
            imgsz=self.cfg.imgsz,
            device=self.device,
            verbose=False,
            **self._precision,
        )
        result = results[0]
        speed = getattr(result, "speed", None) or {}
        return FrameResult(
            detections=sv.Detections.from_ultralytics(result),
            inference_ms=float(sum(v for v in speed.values() if isinstance(v, (int, float)))),
        )
