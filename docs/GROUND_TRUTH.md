# Ground truth, and why the Auditor does not need much of it

## The circularity problem

Counts used to score a detector must not come from that detector. Reviewing the
pipeline's own `events.csv` and calling it truth would bake every failure mode
into the labels those failures are measured against, and the resulting accuracy
figure would be meaningless.

## The method: space-time slit scan

`scripts/ground_truth.py` reduces a clip to a single image. It takes the pixel
rows lying on the counting line, collapses them to one row per frame, and stacks
those rows down the page. Horizontal position is preserved; vertical position
becomes time. A vehicle crossing the line sweeps a streak through this image, so
counting vehicles becomes counting streaks — one image instead of a thousand
frames.

The method sees only pixels. It is independent of YOLO, of the tracker, and of
every threshold in the pipeline.

```bash
python scripts/ground_truth.py scenes/highway_sparse.yaml --scale 0.35
python scripts/ground_truth.py scenes/urban_dense.yaml --x0 230 --x1 430 --vscale 1.6
```

## Where it works, and where it fails

On `highway_sparse` it works cleanly. Nine vehicles appear as nine unambiguous
streaks: two long white blocks (articulated trucks, crossing ~0–2.5 s and
~16–19 s), four compact blocks on the near carriageway, and three thin fast
streaks on the far one. That count — **9 total, 7 cars, 2 trucks** — is recorded
in the scene profile with the reasoning attached.

Reading it also corrected a labelling error. The profile originally called the
two directions `northbound` and `southbound`, and had them inverted relative to
the line's own sense. Matching event timestamps against streak times settled it:
the detector's crossings at 1.04, 9.04, 14.6, 19.6 and 20.08 s are the near
carriageway, and the two at 3.24 and 16.84 s are the far one. The profile now
uses `toward` and `away`, which are checkable against the scan; compass bearings
are not.

On `urban_dense` the method **fails**, and the failure is informative. In
stop-and-go congestion a vehicle dwells on the line for seconds rather than
crossing it, so its streak stretches vertically until it merges with its
neighbours and with the vehicles in adjacent lanes. The full-width scan is an
unreadable smear. Restricting the scan to a single lane recovers separable
streaks, but at the cost of labelling one lane at a time.

The general statement is worth putting in the paper:

> Ground truth is hardest to obtain exactly where the system is least reliable.
> Congestion both degrades counting accuracy and defeats the independent
> verification that would measure the degradation.

## The consequence: a label-free training signal

Hand-counting does not scale, and the scenes where it is most needed are the
ones where it is least possible. That pressure produced a better formulation of
the Auditor's objective.

The obvious target is absolute counting error, which needs a label per clip. The
target actually used is **count drift**:

```
drift = count(corrupted clip) − count(clean clip)
```

Same clip, same pipeline, same seed, differing only in the corruption. Because
corruption preserves the true count, every unit of drift is a counting error
introduced by degradation — known exactly, with no human label anywhere in the
loop. One hand-counted scene yields 35 supervised examples; a hundred would
yield 3,500.

**This is a proxy, and the paper must present it as one.** If the clean run
carries error `e₀` and the corrupted run carries `e_c`, drift measures
`e_c − e₀`, not `e_c`. It is the correct target for *detecting* degradation,
which is the deployable capability. Turning it into absolute error needs a
per-scene offset, and that is what the small hand-counted set is for.

The net effect is a stronger claim than the one the plan started with: the
Auditor requires **no human labels to train** — only to validate.

## Scene status

| scene | ground truth | method |
|---|---|---|
| `highway_sparse` | 9 (7 car, 2 truck); 6 toward, 3 away | full-width slit scan, verified |
| `urban_dense` | not labelled at clip level | full-width scan unreadable; usable for drift supervision without labels |
