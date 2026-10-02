"""Metrics.

Phase 1 needs only the counting metrics the paper reports (so we can beat them
on like-for-like terms). The reliability metrics -- cECE, risk-coverage,
degradation-detection AUC -- are the paper's first contribution and arrive with
the Auditor in Phase 4; they are declared here so the vocabulary is fixed early.
"""

from __future__ import annotations

from collections import Counter


def counting_accuracy(predicted: int, truth: int) -> float:
    """The paper's headline metric: 1 - |pred - truth| / truth, floored at 0.

    Floored because an over-count of more than 100% would otherwise report a
    negative "accuracy", which reads as a bug in a results table.
    """
    if truth <= 0:
        return 1.0 if predicted == 0 else 0.0
    return max(0.0, 1.0 - abs(predicted - truth) / truth)


def absolute_error(predicted: int, truth: int) -> int:
    return abs(predicted - truth)


def mape(predicted: int, truth: int) -> float:
    """Mean absolute percentage error for a single scene (so: APE)."""
    if truth <= 0:
        return 0.0 if predicted == 0 else 100.0
    return 100.0 * abs(predicted - truth) / truth


def count_prf(predicted: Counter[str], truth: Counter[str]) -> dict[str, dict[str, float]]:
    """Per-class precision/recall/F1 from *counts*, matching the paper's table.

    With counts rather than matched boxes, a class with pred=p and truth=t has
    tp = min(p, t), fp = max(0, p - t), fn = max(0, t - p). This is the correct
    reading of the original paper's per-class precision/recall, and it is stated
    explicitly here because a reviewer will otherwise assume detection-level PRF.
    """
    out: dict[str, dict[str, float]] = {}
    for name in sorted(set(predicted) | set(truth)):
        p, t = predicted.get(name, 0), truth.get(name, 0)
        tp, fp, fn = min(p, t), max(0, p - t), max(0, t - p)
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        out[name] = {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "predicted": p,
            "truth": t,
        }
    return out


def evaluate_scene(predicted_counts: dict, truth_total: int, truth_per_class: dict) -> dict:
    """One scene's row in the results table."""
    pred_total = int(predicted_counts.get("total", 0))
    pred_per_class = Counter({k: int(v) for k, v in predicted_counts.get("per_class", {}).items()})
    return {
        "predicted_total": pred_total,
        "truth_total": truth_total,
        "counting_accuracy": round(counting_accuracy(pred_total, truth_total), 4),
        "abs_error": absolute_error(pred_total, truth_total),
        "ape": round(mape(pred_total, truth_total), 2),
        "per_class": count_prf(pred_per_class, Counter(truth_per_class)),
    }
