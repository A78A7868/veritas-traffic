"""The frame loop: source -> detect -> track -> count (-> audit, from Phase 4).

Kept as a generator so the CLI, the experiment harness and the GUI all consume
the *same* loop. That matters for a claim in the paper: the desktop app and the
batch runs must produce identical counts on identical input, and they do because
there is only one implementation.
"""

from __future__ import annotations

import time
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import supervision as sv

from .config import RunConfig, SceneConfig
from .corrupt import CorruptionSpec
from .counting import CrossingEvent, VehicleCounter
from .detect import Detector
from .telemetry import TelemetryAccumulator
from .track import TrackRegistry


@dataclass
class FrameOutput:
    """What the loop hands back for each frame."""

    frame_idx: int
    timestamp_s: float
    frame: np.ndarray
    detections: sv.Detections
    hits: np.ndarray
    new_events: list[CrossingEvent]
    inference_ms: float


@dataclass
class RunSummary:
    """End-of-clip roll-up. Feeds the FPS table the original paper never reported."""

    scene: str
    clip: str
    model: str
    tracker: str
    device: str
    corruption: str = "none"
    frames: int = 0
    duration_s: float = 0.0
    wall_time_s: float = 0.0
    mean_inference_ms: float = 0.0
    counts: dict = field(default_factory=dict)
    gated_away: int = 0
    cooled_down: int = 0

    @property
    def fps(self) -> float:
        return self.frames / self.wall_time_s if self.wall_time_s > 0 else 0.0

    def as_dict(self) -> dict:
        payload = {
            "scene": self.scene,
            "clip": self.clip,
            "model": self.model,
            "tracker": self.tracker,
            "device": self.device,
            "corruption": self.corruption,
            "frames": self.frames,
            "duration_s": round(self.duration_s, 3),
            "wall_time_s": round(self.wall_time_s, 3),
            "fps": round(self.fps, 2),
            "mean_inference_ms": round(self.mean_inference_ms, 2),
            "gated_away": self.gated_away,
            "cooled_down": self.cooled_down,
        }
        payload.update(self.counts)
        return payload


class Pipeline:
    """One clip, one configuration, one pass."""

    def __init__(
        self,
        scene: SceneConfig,
        cfg: RunConfig,
        detector: Detector | None = None,
        corruption: CorruptionSpec | None = None,
        collect_telemetry: bool = False,
    ):
        self.scene = scene
        self.cfg = cfg
        # Traffic-C is applied in memory rather than written out: corruptions are
        # deterministic given (name, severity, seed, frame index), so the 70-video
        # grid regenerates identically on demand and never has to exist on disk.
        self.corruption = corruption
        self._transform = corruption.transform() if corruption else None
        self.detector = detector or Detector(cfg)
        self.registry = TrackRegistry()
        self.counter = VehicleCounter(
            line=scene.line,
            min_track_hits=cfg.min_track_hits,
            class_names=self.detector.names,
            roi=scene.roi,
            crossing_threshold=cfg.crossing_threshold,
            cooldown_frames=cfg.cooldown_frames,
        )
        self.collect_telemetry = collect_telemetry
        self.telemetry: TelemetryAccumulator | None = None
        self.summary = RunSummary(
            scene=scene.name,
            clip=str(scene.clip),
            model=cfg.model,
            tracker=cfg.tracker,
            device=self.detector.device,
            corruption=corruption.slug if corruption else "none",
        )

    def run(self, clip_path: str | Path, max_frames: int | None = None) -> Iterator[FrameOutput]:
        """Iterate the clip. Caller decides what to do with each frame."""
        clip_path = Path(clip_path)
        if not clip_path.exists():
            raise FileNotFoundError(f"clip not found: {clip_path}")

        capture = cv2.VideoCapture(str(clip_path))
        if not capture.isOpened():
            raise RuntimeError(f"could not open video: {clip_path}")

        fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
        self.fps = fps
        if self.collect_telemetry:
            width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)) or 1920
            height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 1080
            self.telemetry = TelemetryAccumulator(
                window_frames=max(1, round(self.cfg.window_seconds * fps)),
                frame_area=width * height,
                min_track_hits=self.cfg.min_track_hits,
                line=self.scene.line,
            )
        self.detector.reset()
        inference_total = 0.0
        frame_idx = 0
        started = time.perf_counter()

        try:
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                if max_frames is not None and frame_idx >= max_frames:
                    break

                timestamp_s = frame_idx / fps
                if self._transform is not None:
                    frame = self._transform(frame, frame_idx)
                result = self.detector.track(frame)
                hits = self.registry.update(result.detections, frame_idx)
                new_events = self.counter.update(
                    result.detections,
                    hits,
                    frame_idx=frame_idx,
                    timestamp_s=timestamp_s,
                    frame_shape=frame.shape[:2],
                )
                if self.telemetry is not None:
                    self.telemetry.update(frame, result.detections, hits, frame_idx)
                inference_total += result.inference_ms

                yield FrameOutput(
                    frame_idx=frame_idx,
                    timestamp_s=timestamp_s,
                    frame=frame,
                    detections=result.detections,
                    hits=hits,
                    new_events=new_events,
                    inference_ms=result.inference_ms,
                )
                frame_idx += 1
        finally:
            capture.release()
            if self.telemetry is not None and frame_idx:
                # Close any partial trailing window so its frames are not lost.
                self.telemetry.flush(frame_idx - 1)
            self.summary.frames = frame_idx
            self.summary.duration_s = frame_idx / fps if fps else 0.0
            self.summary.wall_time_s = time.perf_counter() - started
            self.summary.mean_inference_ms = inference_total / frame_idx if frame_idx else 0.0
            self.summary.counts = self.counter.state.as_dict()
            self.summary.gated_away = self.counter.gated_away
            self.summary.cooled_down = self.counter.cooled_down
