"""Configuration objects. Scene profiles live in YAML so a camera is described once.

A scene profile pins everything that is a property of the *camera*, not of the run:
where the counting line sits, which direction is "in", the ROI, and the
hand-verified ground-truth counts used by the evaluation harness.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, field_validator

# COCO ids for the vehicle classes the paper counts. Kept explicit rather than
# looked up by name so a model with a reordered class map fails loudly.
VEHICLE_CLASSES: dict[int, str] = {
    1: "bicycle",
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
}

TrackerName = Literal["bytetrack", "botsort"]


class LineSpec(BaseModel):
    """A counting line in pixel coordinates, with a human-readable sense of direction."""

    x1: int
    y1: int
    x2: int
    y2: int
    in_label: str = "in"
    out_label: str = "out"

    @classmethod
    def parse(cls, raw: str) -> LineSpec:
        """Parse the CLI form ``x1,y1,x2,y2``."""
        parts = [p.strip() for p in raw.split(",")]
        if len(parts) != 4:
            raise ValueError(f"line must be 'x1,y1,x2,y2', got {raw!r}")
        try:
            x1, y1, x2, y2 = (int(p) for p in parts)
        except ValueError as exc:
            raise ValueError(f"line coordinates must be integers, got {raw!r}") from exc
        if (x1, y1) == (x2, y2):
            raise ValueError("line start and end must differ")
        return cls(x1=x1, y1=y1, x2=x2, y2=y2)


class GroundTruth(BaseModel):
    """Hand-verified counts for a clip. Direction -> class -> count."""

    total: int
    per_class: dict[str, int] = Field(default_factory=dict)
    per_direction: dict[str, int] = Field(default_factory=dict)
    notes: str = ""


class SceneConfig(BaseModel):
    """Everything known about one camera/clip."""

    name: str
    clip: str
    line: LineSpec
    roi: list[tuple[int, int]] | None = None
    camera_id: str = "unknown"
    conditions: list[str] = Field(default_factory=list)
    ground_truth: GroundTruth | None = None

    @field_validator("roi")
    @classmethod
    def _roi_is_a_polygon(cls, v: list[tuple[int, int]] | None) -> list[tuple[int, int]] | None:
        if v is not None and len(v) < 3:
            raise ValueError("roi needs at least 3 points")
        return v

    @classmethod
    def load(cls, path: str | Path) -> SceneConfig:
        data = yaml.safe_load(Path(path).read_text())
        return cls.model_validate(data)

    def resolve_clip(self, base: str | Path | None = None) -> Path:
        """Clip paths in a profile are relative to the profile's own directory."""
        p = Path(self.clip)
        if p.is_absolute() or base is None:
            return p
        return (Path(base) / p).resolve()


class RunConfig(BaseModel):
    """Per-run knobs: the model, the tracker, and the counting gate."""

    model: str = "yolo11n.pt"
    tracker: TrackerName = "bytetrack"
    device: str | None = None  # None -> auto (mps > cuda > cpu)
    conf: float = Field(0.25, ge=0.0, le=1.0)
    iou: float = Field(0.5, ge=0.0, le=1.0)
    imgsz: int = 640
    half: bool = False
    classes: list[int] = Field(default_factory=lambda: sorted(VEHICLE_CLASSES))

    # Counting gate: a track must survive this many frames before a crossing counts.
    # This is the single biggest lever on the paper's 66-96% accuracy spread --
    # unconfirmed one-frame tracks are what inflate counts in dense scenes.
    min_track_hits: int = Field(3, ge=1)

    # Crossing hysteresis: frames the anchor must stay on the far side before the
    # crossing registers. Suppresses the stop-and-go jitter that inflates counts
    # in congestion (see tests/test_counting.py::test_hysteresis_is_what_suppresses_jitter).
    crossing_threshold: int = Field(3, ge=1)

    # Per-track repeat-crossing suppression, in frames. Off by default: a genuine
    # U-turn is a genuine second crossing.
    cooldown_frames: int = Field(0, ge=0)

    # Telemetry/audit window length in seconds.
    window_seconds: float = Field(5.0, gt=0)

    @field_validator("classes")
    @classmethod
    def _known_classes(cls, v: list[int]) -> list[int]:
        unknown = [c for c in v if c not in VEHICLE_CLASSES]
        if unknown:
            raise ValueError(f"not vehicle classes: {unknown}; known: {sorted(VEHICLE_CLASSES)}")
        return v
