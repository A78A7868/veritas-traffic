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


---

## Phase 3 — telemetry harvest

**2026-10-02** · `yolo11n` · ByteTrack · 5 s windows · 24 features

| scene | windows | \|drift\| mean | \|drift\| max | nonzero |
|---|---|---|---|---|
| urban_dense | 324 | 7.39 | 27 | 286 / 324 |
| highway_sparse | 180 | 0.07 | 1 | — |

Moving from clip-level to window-level labels removed the collapse regime that
inflated Phase 2's headline: |drift| now tops out at 27 rather than 168, so the
signal is no longer dominated by cells where the detector simply went blind.

No NaNs, no constant columns, no dropped crossings — window counts sum exactly
to the clip total.

### Finding: the tracking family carries the signal, the image family does not

Univariate Spearman against |drift| on `urban_dense` (324 windows):

| family | n | mean \|ρ\| | max \|ρ\| |
|---|---|---|---|
| tracking | 17 | **0.426** | **0.672** (`det_per_frame`) |
| image | 7 | 0.120 | 0.235 (`mean_luminance`) |

Every one of the top 12 features is a tracking feature. Three image features are
not significant at all: `laplacian_var` (p=0.73), `edge_density` (p=0.26),
`colourfulness` (p=0.41).

This was the question Phase 3 existed to answer, and the answer is negative for
the half that was new.

---

## Phase 4 — the Auditor

**2026-10-02** · `HistGradientBoostingRegressor`, absolute-error loss, quantile
heads at 0.1/0.9 · leave-one-group-out · `urban_dense`, 324 windows

### Leave-one-corruption-out

Train on every degradation type but one, predict error under the type never
seen. This is **not** camera transfer — see the limitation below — but it is a
deployable question in its own right: does the Auditor generalise to a failure
mode nobody anticipated?

| features | ρ | MAE |
|---|---|---|
| **tracking (17)** | **+0.762** (p=1e-62) | **3.11** |
| image (7) | +0.376 (p=2e-12) | 5.60 |
| both (24) | +0.702 (p=2e-49) | 3.39 |
| best single feature (`det_per_frame`) | −0.672 | — |

**Adding the image family makes the model worse.** Tracking-only reaches ρ 0.762;
combined drops to 0.702 and MAE rises from 3.11 to 3.39. Seven weak, correlated
columns dilute seventeen strong ones. The honest conclusion is that the
image-quality family does not earn its place, and the paper should report the
tracking-only model as the system.

The Auditor does beat the hand-picked single feature (0.762 vs 0.672), and
unlike a bare correlation it emits a magnitude — MAE 3.11 vehicles per 5-second
window — which is what an operator can actually act on.

### Finding: fog is where it fails

| held-out corruption | ρ | MAE |
|---|---|---|
| rain | +0.829 | 3.58 |
| low_light | +0.819 | 4.17 |
| jpeg_compression | +0.748 | 4.27 |
| downscale | +0.747 | 2.34 |
| gaussian_noise | +0.741 | 3.98 |
| motion_blur | +0.706 | 3.56 |
| **fog** | **+0.119** | 1.99 |

Six of seven degradations transfer cleanly at ρ 0.70–0.83. Fog collapses to 0.119.

This is the same anomaly Phase 2 found from the other direction: fog is the only
corruption that drives **over**-counting (+42 at s5 on this clip) while tracker
identities *fall*. Every other degradation suppresses detections and the count
with them. An Auditor that has never seen fog has learned "degradation means
fewer vehicles", and fog breaks that rule.

The result is a precise statement of the method's limit: it generalises across
degradations that share a failure direction, and fails on one that inverts it.
That is more useful than an averaged number, and it is a concrete argument for
the Traffic-C grid as an evaluation tool — a single mixed test set would have
hidden it.

### Limitation: this is one camera, and it is not the headline

`--group camera` refuses to run on this data, by design:

```
only 1 camera group(s) present: ['overpass_b'].
Leave-one-group-out needs at least 2. Harvest more before reporting.
```

`highway_sparse` is excluded on measured grounds (|drift| ≤ 1 — no dynamic range
to learn from). So every number above is within-camera, and must be reported as
generalisation across **degradation types**, never across viewpoints.

### Why the real-weather cameras did not supply the holdout

Five AAU RainSnow cameras were staged with lines placed at the measured median
detection height rather than by eye. They still yield only 2–6 crossings per
minute: these are quiet Danish intersections, and `hadsundvej`'s 79 tracks are
largely a car park of stationary vehicles. Two further cameras were dropped
outright — `hobrovej` (2 detections in 200 sampled frames at any model setting)
and `egensevej` (90 detections all at y≈228, a static false positive rather than
traffic).

Per-window counts that small cannot carry count-drift supervision: with a clean
count of 3, |drift| is bounded at 3, and most windows would be labelled 0. The
constraint is traffic volume, not code.

**What is needed is a second high-volume camera**, not more cameras of any kind.
