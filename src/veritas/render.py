"""Overlay drawing. Shared by the CLI's --save-video and (later) the GUI pane."""

from __future__ import annotations

import numpy as np
import supervision as sv

from .config import LineSpec
from .counting import CountState


class Renderer:
    """Boxes, labels, traces, the counting line, and a count readout."""

    def __init__(
        self,
        line: LineSpec,
        class_names: dict[int, str],
        trace_length: int = 30,
        frame_width: int = 1920,
    ):
        self.class_names = class_names
        # Annotation sizes scale with resolution: a 4K clip and a 720p clip must
        # produce equally readable overlays, since both end up as paper figures.
        self.scale = max(0.5, frame_width / 1920)
        thickness = max(1, round(2 * self.scale))
        self.box = sv.BoxAnnotator(thickness=thickness)
        self.label = sv.LabelAnnotator(
            text_scale=0.45 * self.scale,
            text_thickness=thickness,
            text_padding=max(2, round(5 * self.scale)),
        )
        self.trace = sv.TraceAnnotator(trace_length=trace_length, thickness=thickness)
        self.line_zone_annotator = sv.LineZoneAnnotator(
            thickness=thickness,
            text_scale=0.6 * self.scale,
            custom_in_text=line.in_label,
            custom_out_text=line.out_label,
        )

    def _labels(self, detections: sv.Detections, hits: np.ndarray) -> list[str]:
        labels = []
        for i in range(len(detections)):
            cls = int(detections.class_id[i]) if detections.class_id is not None else -1
            name = self.class_names.get(cls, str(cls))
            tid = detections.tracker_id[i] if detections.tracker_id is not None else "-"
            conf = float(detections.confidence[i]) if detections.confidence is not None else 0.0
            # The hit count is drawn on purpose: it makes the confirmation gate
            # visible while tuning min_track_hits.
            hit = int(hits[i]) if i < len(hits) else 0
            labels.append(f"#{tid} {name} {conf:.2f} h{hit}")
        return labels

    def draw(
        self,
        frame: np.ndarray,
        detections: sv.Detections,
        hits: np.ndarray,
        line_zone: sv.LineZone,
        state: CountState,
    ) -> np.ndarray:
        canvas = frame.copy()
        if len(detections):
            # Early frames (and any frame the tracker drops) arrive without IDs;
            # the trace annotator hard-errors on those, so draw boxes only.
            if detections.tracker_id is not None:
                canvas = self.trace.annotate(canvas, detections=detections)
            canvas = self.box.annotate(canvas, detections=detections)
            canvas = self.label.annotate(
                canvas, detections=detections, labels=self._labels(detections, hits)
            )
        canvas = self.line_zone_annotator.annotate(canvas, line_counter=line_zone)
        return self._draw_readout(canvas, state)

    def _draw_readout(self, canvas: np.ndarray, state: CountState) -> np.ndarray:
        import cv2

        lines = [f"total {state.total}"]
        lines += [f"{name} {n}" for name, n in sorted(state.per_class.items())]
        size = 0.8 * self.scale
        step = round(30 * self.scale)
        y = step
        for text in lines:
            org = (round(14 * self.scale), y)
            cv2.putText(canvas, text, org, cv2.FONT_HERSHEY_SIMPLEX, size, (0, 0, 0),
                        max(3, round(5 * self.scale)), cv2.LINE_AA)
            cv2.putText(canvas, text, org, cv2.FONT_HERSHEY_SIMPLEX, size, (255, 255, 255),
                        max(1, round(2 * self.scale)), cv2.LINE_AA)
            y += step
        return canvas
