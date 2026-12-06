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

---

## Phase 4b — cross-camera holdout on UA-DETRAC (M1–M5)

**2026-12-06** · `yolo11n.pt` · ByteTrack · imgsz 640 · conf 0.25 · 5 s windows · cloud CPU (4 vCPU, no GPU) · torch 2.15.0 · ultralytics 8.4.227 · harvest seed 0

Data: full UA-DETRAC train sequences, frames from the `detrac-v1` release (Kaggle
`bratjay/ua-detrac-orig`), transcoded at 25 fps. Annotations from
`DETRAC-Train-Annotations-XML`; only MVI_20011 and MVI_20032 were available for
this run (the MVI_20035 / MVI_20061 XMLs were not yet uploaded).

| scene | sequence | frames | windows | clean count | true crossings | accuracy |
|---|---|---|---|---|---|---|
| detrac_cam01 | MVI_20011 | 664 | 6 | 41 | 44 | 0.932 |
| detrac_cam02 | MVI_20032 | 437 | 4 | 6 | 6 | 1.000 |
| detrac_cam03 | MVI_20035 | 800 | 7 | 51 | — | — |
| detrac_cam04 | MVI_20061 | 800 | 7 | 25 | — | — |

### M1 — line validation

- **cam01**: y=118 gives 44 true crossings, 7.3 per window (min 1, max 9). The sweep's
  best line is y=120 (45), so the probe-frame line is already within one crossing of
  optimal. Kept.
- **cam02**: only 9 annotated targets in the whole sequence and 6 crossings at *any*
  full-width line (1.5 per window). This is a volume limit, not a line problem — the
  same failure as the RainSnow cameras. Kept in the harvest but it carries almost no
  drift range (|drift| max 2).
- **cam03 / cam04**: not validated (no XML yet). Their clean counts (51, 25) show
  adequate volume.

### M2 — harvest

36 cells per camera (clean + 7 corruptions × 5 severities), 864 windows in all.
|drift| mean / max: cam01 0.94 / 10, cam02 0.20 / 2, cam03 1.86 / 11, cam04 0.43 / 5.

Total drift summed over severities, per corruption:

| corruption | cam01 | cam02 | cam03 | cam04 |
|---|---|---|---|---|
| downscale | −12 | −1 | −64 | −4 |
| fog | −5 | 0 | −15 | −5 |
| gaussian_noise | −5 | −1 | −23 | −3 |
| jpeg_compression | −11 | −2 | −42 | −6 |
| low_light | −4 | −1 | −23 | −1 |
| motion_blur | −85 | −12 | −151 | −48 |
| rain | −68 | −12 | −98 | −42 |

### Headline — leave-one-camera-out, signed drift (`--group camera --target drift`)

| family | ρ | MAE | sign agreement (|y|≥2) | 0.1–0.9 coverage |
|---|---|---|---|---|
| tracking (17) | +0.394 | 0.90 | 0.95 | 0.70 |
| image (7) | +0.397 | 0.91 | 0.84 | 0.71 |
| line (4) | +0.161 | 1.31 | 0.71 | 0.57 |
| **both (24)** | **+0.469** | **0.86** | **0.96** | 0.68 |
| tracking_line (21) | +0.366 | 0.89 | 0.86 | 0.68 |
| all (28) | +0.374 | 0.87 | 0.88 | 0.70 |

Best single feature (`mean_box_area`) ρ +0.459. Per held-out camera (both): cam01
+0.525, cam02 +0.444, cam03 +0.539, cam04 +0.567. **This is the first
cross-viewpoint number**: the Auditor transfers to all four unseen cameras at
ρ 0.44–0.57, but only marginally beats the single best feature, and drift on these
clips is small (mean |y| 0.94), so MAE is small partly because the target is.

### M3 — fog re-test

Fog does **not** over-count on UA-DETRAC. Its total drift is −5, 0, −15, −5: mild
under-counting, concentrated at severity 5. The Phase 4 over-count mechanism
(overpass_b, +42 at s5) does not reproduce at 960×540 on these viewpoints, so this
data cannot confirm or refute that the signed model fixes it. Leave-one-corruption-out
on DETRAC (tracking_line, best family): held-out fog ρ +0.321, MAE 0.38 — weaker than
the other six (0.41–0.68), on the smallest drift range. The overpass_b clip, which is
where fog over-counts, could not be fetched in this environment (media.roboflow.com
blocked), so the direct re-test is still open.

#### M3 re-test on overpass_b (2026-12-06, local M1, MPS)

`yolo11n.pt` · ByteTrack · conf 0.25 · seed 0 · ultralytics 8.4.228, torch 2.15.0,
scikit-learn 1.9.1 · `urban_dense` (vehicles-2.mp4, overpass_b), full 7×5 grid,
324 windows, re-harvested with the line-proximity columns. Clean count is 194
(Phase 2 had 168 on older ultralytics). Files: `experiments/results/m3/`; scored by
`experiments/05_fog_retest.py`.

The over-count reproduces: fog drift by severity −13, −11, 0, **+18, +36**. Of 45
fog windows, 23 over-count and 18 under-count; across all 324 windows there are 53
over-counts, 23 of them from fog.

Leave-one-corruption-out, scored on the held-out fog fold only (sign: windows with
|drift| ≥ 2, n=27; an unsigned model always says "+", so its sign score is the
over-count share):

| features | target | ρ | MAE | sign | 0.1–0.9 coverage |
|---|---|---|---|---|---|
| tracking (Phase 4, old harvest) | \|drift\| | +0.119 | 1.99 | — | — |
| tracking (Phase 4 setup, this harvest) | \|drift\| | −0.208 | 2.37 | 1.00* | 0.53 |
| tracking + line | \|drift\| | −0.074 | 2.12 | 1.00* | 0.47 |
| tracking | signed drift | −0.188 | 4.25 | 0.44 | 0.33 |
| line | signed drift | **+0.324** (p=0.03) | 2.74 | 0.63 | 0.58 |
| **tracking + line (the M3 fix)** | signed drift | −0.159 | 3.36 | 0.44 | 0.31 |
| all 28 | signed drift | −0.322 | 3.19 | 0.56 | 0.38 |

**The fix does not work on unseen fog.** The signed tracking+line model predicts a
mean drift of −1.75 on the fog windows that actually over-count by +3.30: it still
says "fewer vehicles". With fog held out, only 30 over-count windows remain in
training, so the signed head never learns the over-count direction. The other six
corruptions are unaffected (tracking+line signed, held-out ρ 0.74–0.88).

The line family alone is the only configuration with a positive, significant fog
ranking (ρ +0.32), so it carries some of the signal. When fog is *seen* in training
(leave-one-severity-out over all corruptions), tracking+line signed reaches fog
ρ +0.34, sign 0.74, against tracking-only ρ −0.16, sign 0.63. Reading: the line
features can describe the fog over-count once the model has examples of it, but no
feature set lets the Auditor anticipate an error direction it has never seen.

### M4 — absolute error against annotations (`--target error`, cam01 + cam02)

- **Leave-one-corruption-out**: line features ρ +0.691, MAE 0.89, sign 0.96, coverage
  0.77; tracking ρ +0.661, MAE 0.76, coverage 0.64. Held-out fog ρ +0.832.
  Line-proximity features earn their place on true error, not just on drift.
- **Leave-one-camera-out with only two cameras fails**: pooled ρ −0.46 and interval
  coverage 0.13–0.28, although each held-out camera alone is positive (+0.35, +0.41).
  The model's offset learned on one camera is wrong for the other — two cameras, one
  of them nearly empty, cannot fit a viewpoint-independent error model. Needs the
  cam03/cam04 annotations.
- Interval coverage is under nominal everywhere (0.57–0.81 against 0.80): the
  quantile intervals are too narrow when transferred.

### M5 — selective counting and ablations

Mean |drift| among retained windows as the abstain threshold tightens
(camera holdout, signed drift):

| family | 100 % kept | 80 % | 50 % | 20 % |
|---|---|---|---|---|
| tracking | 0.94 | 0.46 | 0.33 | 0.23 |
| image | 0.94 | 0.40 | 0.29 | 0.38 |
| line | 0.94 | 0.61 | 0.56 | 0.60 |
| **both** | 0.94 | **0.34** | **0.21** | **0.22** |
| all | 0.94 | 0.43 | 0.30 | 0.34 |

Dropping the 20 % of windows the Auditor trusts least removes 64 % of the drift
(0.94 → 0.34) on cameras it never saw. On true error (corruption holdout,
cam01+02) the `all` family goes 1.27 → 0.75 at 80 % and 0.40 at 50 %. On the
two-camera error holdout, abstention makes things *worse* (1.27 → 1.50), consistent
with M4.

Ablation: line features alone are the weakest family for camera transfer (ρ 0.16)
but the strongest for corruption transfer on true error (ρ 0.69). Adding them to
tracking+image (`all`) costs camera transfer (0.47 → 0.37). Model-size ablation
(yolo11s) not run.

### M6 — real weather

Not run: the AAU RainSnow clips are only on Kaggle, which this environment cannot
reach.

Commands:

```bash
python scripts/detrac_truth.py scenes/detrac_cam01.yaml data/annotations/MVI_20011.xml \
    --max-frames 664 --events outputs/detrac_cam01/clean/events.csv
python experiments/02_harvest_telemetry.py scenes/detrac_cam01.yaml \
    --truth-xml data/annotations/MVI_20011.xml --out "$PWD/experiments/artifacts"
python experiments/03_train_auditor.py experiments/artifacts/detrac_cam0{1,2,3,4}_telemetry.csv \
    --group camera --target drift
python experiments/03_train_auditor.py experiments/artifacts/detrac_cam0{1,2}_telemetry.csv \
    --group corruption --target error
```

---

## Phase 4b, continued — all four sunny cameras labelled, and real rain (M1, M4, M6)

**2026-12-06** · same configuration as the entry above (`yolo11n.pt` · ByteTrack · imgsz 640 · conf 0.25 · gate 3 · hysteresis 3 · 5 s windows · cloud CPU · torch 2.15.0 · ultralytics 8.4.227)

New data: MVI_20035 / MVI_20061 annotations (`detrac-v1`), and four rainy sequences
MVI_63554 / 63561 / 63562 / 63563, frames and annotations (`detrac-v2`). cam03/cam04
`count_true` / `error` columns were added to the existing harvests from the XMLs
using the harvest's own window bounds; the same procedure reproduces cam01's
harvested truth columns exactly.

### M1 — remaining lines

| scene | line y | true crossings | per window | best sweep y | counter | accuracy |
|---|---|---|---|---|---|---|
| detrac_cam03 | 108 | 54 | 7.7 | 160–240: 56 | 51 | 0.944 |
| detrac_cam04 | 133 | 31 | 4.4 | 100: 35 | 25 | 0.806 |
| detrac_rain_63554 | 240 | 121 | 10.1 | 240 | 46 | 0.380 |
| detrac_rain_63561 | 220 | 157 | 14.3 | 220 | 65 | 0.414 |
| detrac_rain_63562 | 200 | 107 | 10.7 | 200 | 41 | 0.383 |
| detrac_rain_63563 | 220 | 136 | 11.3 | 220 | 45 | 0.331 |

cam03/cam04 lines kept (within 4 crossings of the sweep optimum). The four rainy
sequences are one site — the same elevated highway behind a noise wall, from
slightly different positions — so they share `camera_id: detrac_rain`. Their lines
are the sweep optimum on their own labels.

**The counter loses about 62 % of vehicles in real rain** (197 of 521). It is not
mainly the detector: on every 40th frame, YOLO recall at IoU 0.5 against the
annotated boxes is 0.75–0.82 in rain against 0.86–0.95 on the sunny cameras. The
loss is in tracking and crossing: fast, motion-blurred near-lane vehicles. On
63561, dropping the confirmation gate and hysteresis to 1 raises the count from 65
to 77 of 157; BoT-SORT gives 63. Neither closes the gap.

### M4 — true error, leave-one-camera-out over four sunny cameras

| family | ρ | MAE | sign (|y|≥2) | 0.1–0.9 coverage |
|---|---|---|---|---|
| **tracking (17)** | **+0.414** | **1.46** | 0.88 | 0.32 |
| image (7) | +0.260 | 1.70 | 0.78 | 0.59 |
| line (4) | +0.018 | 2.06 | 0.83 | 0.48 |
| both (24) | +0.367 | 1.51 | 0.90 | 0.35 |
| tracking_line (21) | +0.314 | 1.56 | 0.87 | 0.36 |
| all (28) | +0.310 | 1.60 | 0.86 | 0.39 |

Per held-out camera (tracking): cam01 +0.615, cam02 +0.218, cam03 +0.628, cam04
+0.512. With four cameras the error holdout recovers from the two-camera failure
(ρ −0.46 → +0.41), and selective counting now helps: mean |error| 1.78 → 1.25 at
80 % kept, 0.82 at 50 %. Two caveats: the single feature `mean_hits` (|ρ| 0.473,
negative sign) beats every multivariate family on ranking, and the quantile
intervals are far too narrow across cameras (coverage 0.32 against nominal 0.80).

### M6 — real rain (`experiments/04_real_weather.py`)

Trained on all 864 sunny windows (every Traffic-C cell, synthetic rain included),
target = annotated error. Tested on the 45 clean windows of the four rainy
sequences. Test error mean −7.20 per window; training error mean −1.36.

| family | ρ | MAE | coverage | mean predicted | count corrected by prediction |
|---|---|---|---|---|---|
| tracking | +0.048 | 2.83 | 0.53 | −5.28 | 0.834 |
| image | +0.209 | 5.63 | 0.18 | −1.57 | 0.513 |
| line | +0.095 | 5.31 | 0.29 | −2.12 | 0.561 |
| **both** | −0.114 | **2.46** | 0.47 | **−6.59** | **0.947** |
| tracking_line | −0.133 | 3.03 | 0.29 | −5.11 | 0.820 |
| all | −0.077 | 2.76 | 0.44 | −5.82 | 0.881 |

Predicting zero error: MAE 7.20.

Two answers, and they differ:

- **Level — yes.** The Auditor recognises that real-rain windows are badly
  under-counted, from telemetry alone, having never seen real rain. `both` predicts
  −6.59 per window against a true −7.20; subtracting its prediction lifts total
  counting accuracy on the rain site from 0.378 to 0.947, and its MAE is a third of
  the trivial baseline's.
- **Ranking — no.** Within the rain site, no family orders windows by error
  (|ρ| ≤ 0.21, none significant at n = 45). It knows *that* the site is bad, not
  *which* windows are worst. Intervals under-cover (0.47).

Limits: one rainy site, 45 windows, and the error there is dominated by tracking of
fast near-lane vehicles, which rain worsens but does not solely cause; the sunny
cameras have no comparable near-lane geometry. Model-size ablation (yolo11s) still
not run.

```bash
python experiments/02_harvest_telemetry.py scenes/detrac_rain_63554.yaml \
    --truth-xml data/annotations/MVI_63554.xml --severities --out "$PWD/experiments/artifacts"
python experiments/03_train_auditor.py experiments/artifacts/detrac_cam0{1,2,3,4}_telemetry.csv \
    --group camera --target error
python experiments/04_real_weather.py \
    --train experiments/artifacts/detrac_cam0{1,2,3,4}_telemetry.csv \
    --test experiments/artifacts/detrac_rain_*_telemetry.csv
```

---

## Phase 5 — detector-size ablation: yolo11n vs yolo11s

**2026-12-06** · as above, with `--model weights/yolo11s.pt` · cells: clean plus every corruption at severities 3 and 5 (15 per camera, 360 windows); rain site clean only. yolo11n numbers below are the same 15 cells cut from the full harvest, so both models see identical frames.

### Counting

| scene | truth | yolo11n | yolo11s |
|---|---|---|---|
| detrac_cam01 | 44 | 41 (0.932) | 42 (0.955) |
| detrac_cam02 | 6 | 6 (1.000) | 6 (1.000) |
| detrac_cam03 | 54 | 51 (0.944) | 50 (0.926) |
| detrac_cam04 | 31 | 25 (0.806) | 25 (0.806) |
| rain site (4 clips) | 521 | 197 (0.378) | 223 (0.428) |

On clean sunny footage the larger detector changes nothing. In real rain it recovers
26 more vehicles, but still misses 57 % — consistent with the loss being in
tracking rather than detection.

### Robustness to synthetic corruption (summed drift, four sunny cameras)

| corruption | s3 n | s3 s | s5 n | s5 s |
|---|---|---|---|---|
| downscale | −6 | −9 | −46 | −43 |
| fog | −2 | −2 | −20 | −9 |
| gaussian_noise | −1 | −2 | −29 | −21 |
| jpeg_compression | −1 | 0 | −49 | −38 |
| low_light | +1 | −2 | −27 | −14 |
| motion_blur | −51 | −11 | −120 | −98 |
| rain | −2 | −1 | **−120** | **−6** |

yolo11s nearly eliminates synthetic heavy rain (−120 → −6) and halves the damage
from fog, low light and moderate blur. Mean |error| per window over these cells:
2.16 → 1.58. Yet its real-rain accuracy rises only from 0.38 to 0.43: **Traffic-C
rain is a poor proxy for real rain** on this site.

### Effect on the Auditor (leave-one-camera-out, same 360 windows)

| | yolo11n ρ / MAE / coverage | yolo11s ρ / MAE / coverage |
|---|---|---|
| error, tracking | +0.506 / 1.64 / 0.48 | +0.267 / 1.54 / 0.51 |
| error, best family | +0.506 (tracking) | +0.313 (tracking_line) |
| drift, tracking | +0.412 / 1.27 | +0.413 / 0.83 |
| drift, both | +0.483 / 1.25 | +0.360 / 0.86 |
| real rain, both: corrected accuracy | 0.898 | 0.950 |
| real rain, both: coverage | 0.36 | 0.64 |

A stronger detector leaves less error, and less of it is predictable: ranking falls
(error ρ 0.51 → 0.31) while MAE falls with the target. On real rain the Auditor's
level estimate holds up with either detector (corrected accuracy 0.90–0.95) and its
intervals cover better with yolo11s (0.64), but window ranking is still absent
(|ρ| ≤ 0.26, none significant).
