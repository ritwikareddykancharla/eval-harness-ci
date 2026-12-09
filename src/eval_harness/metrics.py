"""Statistical metrics for judge-vs-human calibration and candidate evaluation."""

from __future__ import annotations

import math
from collections.abc import Sequence

from eval_harness.models import ConfusionMatrix


def confusion_matrix(human_labels: Sequence[bool], judge_labels: Sequence[bool]) -> ConfusionMatrix:
    """Compute binary confusion matrix (positive class = True / PASS)."""
    if len(human_labels) != len(judge_labels):
        raise ValueError("human_labels and judge_labels must have equal length")
    tp = fp = tn = fn = 0
    for h, j in zip(human_labels, judge_labels, strict=True):
        if h and j:
            tp += 1
        elif not h and j:
            fp += 1
        elif not h and not j:
            tn += 1
        else:
            fn += 1
    return ConfusionMatrix(tp=tp, fp=fp, tn=tn, fn=fn)


def cohen_kappa(human_labels: Sequence[bool], judge_labels: Sequence[bool]) -> float:
    """Compute exact Cohen's kappa for binary rater agreement.

    Returns 1.0 when both raters agree on 100% of items (even if single-class),
    and 0.0 when expected agreement == 1.0 with disagreement.
    """
    n = len(human_labels)
    if n == 0 or n != len(judge_labels):
        raise ValueError("Non-empty sequences of equal length required")
    cm = confusion_matrix(human_labels, judge_labels)
    po = (cm.tp + cm.tn) / n
    p_h_pos = (cm.tp + cm.fn) / n
    p_j_pos = (cm.tp + cm.fp) / n
    p_h_neg = 1.0 - p_h_pos
    p_j_neg = 1.0 - p_j_pos
    pe = p_h_pos * p_j_pos + p_h_neg * p_j_neg
    if math.isclose(1.0 - pe, 0.0, abs_tol=1e-12):
        return 1.0 if math.isclose(po, 1.0, abs_tol=1e-12) else 0.0
    return (po - pe) / (1.0 - pe)


def _average_ranks(values: Sequence[float]) -> list[float]:
    """Assign 1-based fractional (average) ranks handling ties accurately."""
    n = len(values)
    indexed = sorted(enumerate(values), key=lambda kv: kv[1])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and indexed[j + 1][1] == indexed[i][1]:
            j += 1
        avg_rank = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[indexed[k][0]] = avg_rank
        i = j + 1
    return ranks


def spearman_rho(xs: Sequence[float], ys: Sequence[float]) -> float:
    """Compute exact Spearman rank correlation coefficient with tie handling."""
    n = len(xs)
    if n < 2 or n != len(ys):
        raise ValueError("Need at least 2 paired observations of equal length")
    rx = _average_ranks(xs)
    ry = _average_ranks(ys)
    mean_x = sum(rx) / n
    mean_y = sum(ry) / n
    num = sum((a - mean_x) * (b - mean_y) for a, b in zip(rx, ry, strict=True))
    den_x = math.sqrt(sum((a - mean_x) ** 2 for a in rx))
    den_y = math.sqrt(sum((b - mean_y) ** 2 for b in ry))
    if math.isclose(den_x * den_y, 0.0, abs_tol=1e-12):
        return 0.0
    return num / (den_x * den_y)


def binary_classification_metrics(cm: ConfusionMatrix) -> tuple[float, float, float, float]:
    """Return (accuracy, precision, recall, f1) from a ConfusionMatrix."""
    total = cm.tp + cm.fp + cm.tn + cm.fn
    if total == 0:
        return 0.0, 0.0, 0.0, 0.0
    accuracy = (cm.tp + cm.tn) / total
    precision = cm.tp / (cm.tp + cm.fp) if (cm.tp + cm.fp) > 0 else 0.0
    recall = cm.tp / (cm.tp + cm.fn) if (cm.tp + cm.fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return accuracy, precision, recall, f1


def percentile(values: Sequence[float], pct: float) -> float:
    """Compute linear-interpolated percentile (0..100) for a non-empty sequence."""
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    k = (len(ordered) - 1) * (pct / 100.0)
    lo = math.floor(k)
    hi = math.ceil(k)
    if lo == hi:
        return float(ordered[lo])
    return float(ordered[lo] + (ordered[hi] - ordered[lo]) * (k - lo))
