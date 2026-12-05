"""`veritas run --auditor`: per-window verdicts land in audit.csv and summary."""

from __future__ import annotations

import csv
from types import SimpleNamespace

import numpy as np

from veritas.auditor import Auditor
from veritas.cli import _audit
from veritas.telemetry import TRACKING_FEATURES


def test_audit_writes_one_verdict_per_window(tmp_path):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, len(TRACKING_FEATURES)))
    y = np.abs(X[:, 0]) * 4
    auditor = Auditor(family="tracking", abstain_threshold=3.0).fit(X, y)

    rows = []
    for i in range(4):
        row = {f: float(rng.normal()) for f in TRACKING_FEATURES}
        row["det_per_frame"] = 3.0 if i == 2 else 0.0
        row.update(window_start=float(i * 10), window_end=float(i * 10 + 9))
        rows.append(row)
    events = [SimpleNamespace(frame_idx=f) for f in (1, 2, 15, 25, 39)]
    pipeline = SimpleNamespace(
        telemetry=SimpleNamespace(rows=rows), counter=SimpleNamespace(events=events)
    )

    rollup = _audit(pipeline, auditor, tmp_path)
    table = list(csv.DictReader(open(tmp_path / "audit.csv")))
    assert [int(t["count"]) for t in table] == [2, 1, 1, 1]
    assert rollup["windows"] == 4
    assert rollup["abstained"] == sum(int(t["abstain"]) for t in table)
    assert rollup["retained_count"] == sum(
        int(t["count"]) for t in table if t["abstain"] == "0"
    )
