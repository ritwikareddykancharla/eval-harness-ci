"""Unit tests for Cohen's kappa, Spearman's rho, confusion matrix, and classification metrics."""

from __future__ import annotations

import math

import pytest

from eval_harness.metrics import (
    binary_classification_metrics,
    cohen_kappa,
    confusion_matrix,
    percentile,
    spearman_rho,
)


def test_confusion_matrix_counts() -> None:
    human = [True, True, True, False, False, False]
    judge = [True, True, False, True, False, False]
    cm = confusion_matrix(human, judge)
    assert (cm.tp, cm.fp, cm.tn, cm.fn) == (2, 1, 2, 1)


def test_cohen_kappa_perfect_and_known_value() -> None:
    assert cohen_kappa([True, False, True, False], [True, False, True, False]) == pytest.approx(1.0)
    # 20 items: TP=9, FP=1, TN=9, FN=1 -> po=0.9, pe=0.5 -> kappa=0.8
    human = [True] * 10 + [False] * 10
    judge = [True] * 9 + [False] + [True] + [False] * 9
    assert cohen_kappa(human, judge) == pytest.approx(0.8)


def test_cohen_kappa_always_true_judge_scores_zero() -> None:
    human = [True] * 10 + [False] * 10
    judge = [True] * 20
    assert cohen_kappa(human, judge) == pytest.approx(0.0)


def test_cohen_kappa_single_class_perfect() -> None:
    assert cohen_kappa([True, True, True], [True, True, True]) == pytest.approx(1.0)


def test_spearman_rho_monotonic_inverse_and_ties() -> None:
    assert spearman_rho([1, 2, 3, 4, 5], [1, 2, 3, 4, 5]) == pytest.approx(1.0)
    assert spearman_rho([1, 2, 3, 4, 5], [5, 4, 3, 2, 1]) == pytest.approx(-1.0)
    # Tied values
    rho = spearman_rho([5, 5, 2, 2, 1], [5, 4, 2, 2, 1])
    assert 0.9 < rho <= 1.0
    # Constant vector -> 0.0
    assert spearman_rho([3, 3, 3], [1, 2, 3]) == pytest.approx(0.0)


def test_binary_classification_metrics() -> None:
    cm = confusion_matrix([True, True, False, False], [True, False, True, False])
    acc, prec, rec, f1 = binary_classification_metrics(cm)
    assert math.isclose(acc, 0.5)
    assert math.isclose(prec, 0.5)
    assert math.isclose(rec, 0.5)
    assert math.isclose(f1, 0.5)


def test_percentile_interpolation() -> None:
    assert percentile([10, 20, 30, 40, 50], 50) == pytest.approx(30.0)
    assert percentile([10, 20, 30, 40, 50], 95) == pytest.approx(48.0)
    assert percentile([], 95) == 0.0
