# Results log

Append-only. Every entry carries its full configuration — a number without its configuration is not a result.

---

## Phase 1 — baseline pipeline

**2026-10-02** · `yolo11n.pt` · ByteTrack · gate 3 · hysteresis 3 · conf 0.25 · Apple Silicon / MPS · torch 2.14.1 · ultralytics 8.4.171

| scene | resolution | frames | counted | car | truck | FPS | inference | gated |
|---|---|---|---|---|---|---|---|---|
| highway_sparse | 3840×2160 | 538 | 7 | 6 | 1 | 16.3 | 24.9 ms | 44 |
| urban_dense | 1920×1080 | 1275 | 168 | 150 | 18 | 26.9 | 22.2 ms | 2092 |

Ground truth is not yet hand-verified, so these are counts, not accuracies. Phase 2 supplies the labels.

### Throughput

Both scenes run above 16 FPS on a laptop GPU with the smallest model, including 4K. The source paper reports no FPS at all despite "real-time" in its title, so this table is already a contribution — and it establishes that the headroom for the Auditor (a ~50 KB regressor over cheap features) is ample.

### Observation: ID churn separates easy from hard scenes before any training

| scene | crossings counted | highest track ID issued | churn ratio |
|---|---|---|---|
| highway_sparse | 7 | 82 | **11.7** |
| urban_dense | 168 | 10,169 | **60.5** |

The tracker issues roughly 60 identities per vehicle actually counted in the congested scene, against 12 in the sparse one — a **5× separation on a feature that costs nothing to compute**, visible on the first run, with no labels and no model fitted.

This is the first direct support for RQ1. The Auditor's premise is that tracking instability carries information about counting error; ID churn is the crudest possible proxy for that instability, and it already orders the two scenes correctly by difficulty. It does not prove the premise — two scenes is an anecdote, and churn correlates with vehicle density as well as with degradation, which the Traffic-C severity sweep is designed to separate (density is held constant while degradation varies). But it is the right sign, from the cheapest feature in the set.

### Mechanism check: crossing hysteresis

A stop-and-go track jittering across the line is counted **5 times without hysteresis and once with it** (`tests/test_counting.py::test_hysteresis_is_what_suppresses_jitter`). The gate withheld 2,092 unconfirmed detections in `urban_dense` against 44 in `highway_sparse` — the congestion over-counting mode is real and is being suppressed, and the gated-away count is itself a telemetry feature worth feeding the Auditor.

---

## Phase 2 — ground truth + Traffic-C

_pending_
