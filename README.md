# VERITAS

**Self-auditing vehicle counting at the edge.**
A traffic counter that reports not just *how many* vehicles passed, but *how much that number should be trusted* — and says so without ever seeing ground truth.

---

## The problem

Published YOLO-based traffic counters report accuracy ranges, not accuracies. The case study this work builds on ([Sherifi, ICCA 2025](https://arxiv.org/abs/2604.04080)) reports **66.67%–95.83%** counting accuracy across scenes and notes degradation under adverse weather without quantifying or detecting it.

That range is the problem. A system at 66% that *knows* it is at 66% is operationally useful — you discount the number, or you send someone to clean the lens. A system at 95% that cannot tell you when it has fallen to 66% is not deployable at all.

**Thesis:** counting error is predictable at inference time from tracking telemetry alone.

## The pattern

Every system in this space stops at three stages. VERITAS adds a fourth.

```
detect → track → count → AUDIT
                           ↑
         track lifespans · ID-churn rate · confidence
         distribution · occlusion density · blur,
         contrast, noise · flow coherence
                           ↓
         predicted count error · interval · abstain signal
```

The Auditor is a small regressor over ~20 cheap telemetry features. It never sees the true count.

### Why it trains for free

**Corruption preserves ground truth.** A clip with 48 vehicles still has 48 vehicles after you add fog, rain, motion blur, or compression artefacts. So one clip, swept across corruption type × severity, yields 35 training pairs; a hundred clips yield 3,500.

Better still, the supervision needs **no human labels at all**. The Auditor trains on *count drift* — `count(corrupted) − count(clean)` on the same clip with the same pipeline — and since corruption cannot change the true count, every unit of drift is a counting error introduced by degradation, known exactly. Hand-counted scenes are needed only to *validate*, never to train. See [`docs/GROUND_TRUTH.md`](docs/GROUND_TRUTH.md) for the derivation and its honest limits.

### Traffic-C

Seven corruptions — fog, rain, motion blur, low light, sensor noise, JPEG generation loss, resolution loss — at five severities, applied in memory rather than written to disk, since they are deterministic given `(name, severity, seed, frame index)`.

![Traffic-C grid](paper/figures/traffic_c_native.jpg)

Every corruption is photometric or blur-like: it may change how a pixel looks, never where it is. That invariance is what the free supervision rests on, and a test asserts it directly — a vehicle-scale marker must not move by more than half a pixel at severity 5.

```bash
veritas run --scene scenes/urban_dense.yaml --corrupt fog:3
python experiments/01_build_traffic_c.py scenes/highway_sparse.yaml
```

## Status

| Phase | What | State |
|---|---|---|
| 1 | Baseline `detect → track → count`, CLI, scene profiles, tests | **done** |
| 2 | Ground truth + Traffic-C corruption suite | **done** |
| 3 | Telemetry harvest — 28 features per 5 s window (tracking, image, line-proximity) | **done** |
| 4 | The Auditor — leave-one-corruption-out ρ 0.76, MAE 3.1 (tracking features, one camera) | **done, one camera** |
| 4b | Cross-camera holdout on UA-DETRAC, with annotation-derived truth | in progress: code ready, harvest pending |
| 5 | Selective counting, ablations | |
| 6 | PySide6 desktop app, paper | |

Headline so far: tracking telemetry predicts per-window count drift well across
six of seven unseen degradation types; fog, the one that *over*-counts, does not
transfer (ρ 0.12). Every Auditor number is still within one camera — see
[`experiments/RESULTS.md`](experiments/RESULTS.md).

## Quickstart

```bash
python3.13 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
python scripts/fetch_assets.py          # weights + sample clips; the only step needing network
veritas run --scene scenes/highway_sparse.yaml --model weights/yolo11n.pt --save-video
```

Results land in `outputs/<scene>/`: `events.csv` (one row per crossing — counts are re-derivable from it), `summary.json`, and the annotated MP4. With `--auditor`, `audit.csv` adds one row per window: count, predicted error, 0.1–0.9 interval, and an abstain flag.

```bash
veritas run --source clip.mp4 --line "0,810,1920,810"   # ad-hoc, no profile
veritas eval scenes/urban_dense.yaml                    # scored against ground truth
veritas run --scene scenes/urban_dense.yaml --auditor experiments/artifacts/auditor.joblib
pytest                                                  # 119 tests, no model, no GPU
```

## Baseline numbers

Apple M-series, MPS, `yolo11n`, ByteTrack, gate 3, hysteresis 3. See [`experiments/RESULTS.md`](experiments/RESULTS.md).

| scene | resolution | counted | FPS | inference |
|---|---|---|---|---|
| highway_sparse | 3840×2160 | 7 | 16.3 | 24.9 ms |
| urban_dense | 1920×1080 | 168 | 26.9 | 22.2 ms |

## What makes the counts hold up

Three mechanisms, each pinned by a test:

1. **Track-ID de-duplication** — one vehicle, one count.
2. **A confirmation gate** — a track must survive `min_track_hits` frames before its crossing is admitted. Flicker tracks are what inflate counts in degraded scenes.
3. **Crossing hysteresis** — the anchor must settle on the far side for `crossing_threshold` frames. Without it, a vehicle stopped *on* the line in stop-and-go traffic is counted once per jitter: measured at **5 counts vs 1** for the same track (`tests/test_counting.py::test_hysteresis_is_what_suppresses_jitter`). This is the congestion failure mode behind the low end of published accuracy ranges.

## Repo map

| path | what |
|---|---|
| `src/veritas/` | the package — `detect`, `track`, `counting`, `pipeline`, `metrics`, `render` |
| `scenes/*.yaml` | one profile per camera: counting line, ROI, conditions, ground truth |
| `scripts/` | asset fetch, slit-scan ground truth, Traffic-C contact sheets |
| `experiments/` | the numbered pipeline that produces every figure in the paper |
| `docs/` | [paper notes](docs/PAPER_NOTES.md) · [ground truth](docs/GROUND_TRUTH.md) · [ethics](docs/ETHICS.md) · [reproducibility](docs/REPRODUCIBILITY.md) |
| `tests/` | counting-gate and metric behaviour, synthetic, no model required |

## Scope

Vehicle **counting**. Not identification, not individual tracking, not enforcement. Runs fully offline after setup; nothing leaves the machine. See [`docs/ETHICS.md`](docs/ETHICS.md).

## License

MIT.
