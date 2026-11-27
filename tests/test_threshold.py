#!/usr/bin/env python3
"""Operating-threshold tests: CPU only, synthetic score arrays, no dataset.

Black-box through the one threshold seam, threshold(val_scores, fpr_target,
rule) -> float: the quantile rule's hand-computed (1 - fpr_target) quantile,
the rank rule's k-th highest score with k = floor(fpr_target * n) and its
k/n empirical-FPR arithmetic, and the loud failures (empty validation-good,
k < 1, unknown rule). The returned value is unrounded; rounding stays at the
metric-dict and display edges."""
import numpy as np

try:
    from pytest import raises
except ModuleNotFoundError:
    from mini_pytest import raises

from evaluation import threshold


def test_quantile_rule_matches_hand_computed_quantile():
    val_scores = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    thr = threshold(val_scores, 0.125)
    assert isinstance(thr, float)
    assert thr == 4.5


def test_rank_rule_returns_kth_highest_score_with_k_floor_fpr_times_n():
    val_scores = np.arange(1.0, 214.0)
    thr = threshold(val_scores, 0.02, rule="rank")
    assert thr == 210.0
    assert float((val_scores >= thr).mean()) == 4 / 213


def test_empty_val_scores_raises_under_both_rules():
    with raises(ValueError, match="empty"):
        threshold(np.array([]), 0.02)
    with raises(ValueError, match="empty"):
        threshold(np.array([]), 0.02, rule="rank")


def test_rank_rule_k_below_one_raises():
    with raises(ValueError, match="k < 1"):
        threshold(np.arange(10.0), 0.05, rule="rank")


def test_unknown_rule_raises():
    with raises(ValueError, match="rule"):
        threshold(np.array([1.0, 2.0]), 0.02, rule="median")


def test_returned_threshold_is_unrounded():
    val_scores = np.array([0.1, 0.2, 0.3, 0.523456789, 0.9])
    thr = threshold(val_scores, 0.25)
    assert thr == 0.523456789
    assert thr != round(thr, 4)
