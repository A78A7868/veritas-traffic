"""Writing results out. Everything the paper reports is derived from these files."""

from __future__ import annotations

import csv
import json
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

from .counting import CrossingEvent

EVENT_FIELDS = [
    "frame_idx",
    "timestamp_s",
    "track_id",
    "class_id",
    "class_name",
    "direction",
    "confidence",
]


def write_events_csv(events: Sequence[CrossingEvent], path: str | Path) -> Path:
    """One row per crossing. This is the audit trail -- counts are re-derivable from it."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=EVENT_FIELDS)
        writer.writeheader()
        for event in events:
            writer.writerow(asdict(event))
    return path


def write_json(payload: dict[str, Any], path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, default=str))
    return path


def write_table_csv(rows: Sequence[dict[str, Any]], path: str | Path) -> Path:
    """Generic wide-table writer, used for telemetry windows and benchmark tables."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("")
        return path
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return path
