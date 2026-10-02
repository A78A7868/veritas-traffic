# Source paper, and what VERITAS does differently

## The paper

**Intelligent Traffic Monitoring with YOLOv11: A Case Study in Real-Time Vehicle Detection**
Shkelqim Sherifi. 2025 International Conference on Computer and Applications (ICCA), Bahrain.
[arXiv:2604.04080](https://arxiv.org/abs/2604.04080) · [ResearchGate](https://www.researchgate.net/publication/402639000_Intelligent_Traffic_Monitoring_with_YOLOv11_A_Case_Study_in_Real-Time_Vehicle_Detection)

### What it builds

Pretrained YOLOv11 + BoT-SORT/ByteTrack, PyTorch and OpenCV, wrapped in a Qt desktop application that runs entirely on a local machine with no cloud dependency. The stated contribution is the combination: "integrating lightweight models with an accessible, cloud-independent interface."

### What it reports

| metric | value |
|---|---|
| counting accuracy | 66.67% – 95.83% (scene-dependent) |
| precision, car | 0.97 – 1.00 |
| precision, truck | 1.00 |
| F1, car | 0.90 – 1.00 |
| F1, truck | 0.82 – 1.00 |
| FPS / latency | not reported |

Adverse weather is noted as reducing effectiveness. It is not quantified, and no mechanism detects it.

### What it leaves open

1. **The range is the result.** A 29-point accuracy spread with no way to tell, at runtime, which end you are on.
2. **Weather degradation is asserted, not measured.** No corruption study, no severity axis.
3. **No throughput numbers**, despite "real-time" in the title.
4. **No code, no benchmark, no reproducibility artefacts.**
5. **No uncertainty of any kind** — the system outputs a number with no attached confidence.

## The delta

| | Sherifi 2025 | VERITAS |
|---|---|---|
| pipeline | detect → track → count | detect → track → count → **audit** |
| output | a count | a count **+ predicted error + interval + abstain signal** |
| degradation | noted qualitatively | **Traffic-C**: 7 corruptions × 5 severities, measured |
| error awareness | none | self-supervised error regression from telemetry |
| when unreliable | counts anyway | abstains or escalates to a larger model |
| throughput | unreported | FPS / latency table per model and resolution |
| artefacts | none | code, benchmark, scene profiles, auditor weights |

The contribution is **not** a better detector. It is a reframing: counting as a *reliability* problem rather than an accuracy problem, with the machinery to make reliability estimable.

## Positioning against the wider literature

The YOLOv11-for-traffic literature is dense and uniform — backbone swaps and attention modules reporting incremental mAP ([arXiv:2410.22898](https://arxiv.org/pdf/2410.22898), [ZZ-YOLOv11](https://pmc.ncbi.nlm.nih.gov/articles/PMC12158266/)). None of it addresses runtime self-knowledge. The nearest adjacent work is selective prediction and failure prediction in classification; applying that frame to *counting*, where the quantity of interest is an aggregate over a time window rather than a per-sample label, is where the novelty sits.

## Reading the paper's per-class precision/recall

The original reports per-class precision and recall alongside counting accuracy. With counts rather than matched boxes, the only consistent reading is `tp = min(pred, truth)`, `fp = max(0, pred - truth)`, `fn = max(0, truth - pred)`. `veritas.metrics.count_prf` implements exactly that, and the docstring says so, because a reviewer will otherwise assume detection-level PRF and find the numbers incomparable.
