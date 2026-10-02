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

## Phase 2 — Traffic-C sweep

**2026-10-02** · `yolo11n.pt` · ByteTrack · gate 3 · hysteresis 3 · conf 0.25 · MPS · seed 0
72 runs (2 scenes × 36 cells), ~73 s/cell, run in parallel.

### Count drift under corruption

`drift = count(corrupted) − count(clean)`, same clip, same pipeline, same seed.

**highway_sparse** — clean 7, hand-counted truth 9

| corruption | s1 | s2 | s3 | s4 | s5 |
|---|---|---|---|---|---|
| downscale | +0 | +1 | +1 | +1 | +1 |
| fog | +0 | +0 | +1 | +1 | +1 |
| gaussian_noise | +0 | +0 | +0 | +0 | −1 |
| jpeg_compression | +0 | +0 | +0 | +0 | +0 |
| low_light | +0 | +1 | +0 | +0 | −1 |
| motion_blur | +0 | +1 | +0 | +0 | +0 |
| rain | +0 | +0 | +0 | +1 | +0 |

**urban_dense** — clean 168, unlabelled

| corruption | s1 | s2 | s3 | s4 | s5 |
|---|---|---|---|---|---|
| downscale | −6 | −2 | −3 | −45 | −124 |
| fog | −11 | −4 | +0 | **+16** | **+42** |
| gaussian_noise | +0 | −35 | −95 | −149 | **−168** |
| jpeg_compression | −21 | −28 | −63 | −91 | −146 |
| low_light | −12 | +0 | −37 | −142 | **−168** |
| motion_blur | −29 | −58 | −80 | −109 | −159 |
| rain | −6 | −24 | −76 | −131 | −159 |

### Finding 1: the sparse 4K scene is nearly immune

Drift on `highway_sparse` never exceeds ±1 across all 35 cells, while the same
corruptions drive `urban_dense` to a total count of zero. Vehicles occupy far
more pixels at 4K, so detection survives degradation that erases 1080p vehicles
entirely.

This has a direct methodological consequence: **a sparse scene yields almost no
training signal.** With a drift range of 0–1 there is nothing for an Auditor to
regress. Scene selection for Phases 3–4 must favour load and resolution
pressure, not visual variety.

It is also confounded and must be reported as such — these two scenes differ in
resolution *and* density *and* lighting at once. Separating "4K buys robustness"
from "sparse traffic buys robustness" needs a scene where only one varies, which
is a Phase 3 task.

### Finding 2: degradation can cause *over*-counting

Fog is non-monotone and changes sign: −11, −4, 0, **+16, +42**. At severity 5 the
system reports 210 vehicles where the clean run reports 168 — a 25% over-count.

The mechanism is not track churn. Identities issued *fall* under fog
(10,422 → 8,926) while the count *rises*. Haze suppresses distant vehicles in
the congested far lanes, which never cross the line anyway, while degrading box
stability for near-field vehicles at the line itself.

This matters for the thesis. One cannot assume degradation means under-counting
and apply a one-sided correction: the sign of the error is not recoverable from
severity, and at fog s3 the drift is exactly zero while the scene is visibly
degraded. A system that reports only "conditions are bad" is not enough — which
is the argument for predicting error rather than detecting degradation.

### Finding 3: RQ1 has support, weaker than the headline number

Spearman ρ between zero-cost telemetry and |drift| on `urban_dense` (n=35):

| features | all cells | detector still working (count ≥ 100, n=21) | non-collapse (\|drift\| ≤ 50, n=19) |
|---|---|---|---|
| tracks issued | **−0.850** (p=1e-10) | −0.562 (p=0.008) | −0.454 (p=0.051) |
| detections gated | **−0.875** (p=6e-12) | −0.509 (p=0.018) | −0.361 (p=0.13) |
| severity (reference) | +0.771 | — | +0.288 |

**The headline −0.87 is inflated and should not be reported alone.** In the
collapse regime the relation is near-tautological: noise s5 drives tracks to 753
and the count to 0, so "few tracks" and "large error" are the same fact twice.

Restricted to cells where the detector is still producing counts, two univariate
proxies give ρ ≈ 0.51–0.56 at p < 0.02. That is real, modest, and the honest
version of the claim. Note it is *not* tautological there: fog is the
counter-example, with identities falling while the count rises.

Severity is shown only as a reference — it is unavailable at inference, so it is
not a deployable baseline.

Two hand-picked features at ρ ≈ 0.55 is the floor the Auditor must beat, not the
result. Phase 3 supplies ~20 features including the image-quality family, which
this sweep does not yet measure.

### Caveats

- One camera per scene; cross-camera transfer is untested and is the central risk.
- `urban_dense` has no hand-counted truth, so these are drift figures, not accuracies.
- Corruptions are synthetic. The sim-to-real gap is unmeasured until real adverse-weather footage is added.
- Only `yolo11n` and ByteTrack. Model size and tracker choice are unswept.
