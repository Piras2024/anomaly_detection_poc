#!/usr/bin/env python3
"""F1-max operating-threshold tests: CPU only, synthetic score arrays, no dataset.

Black-box through the one new seam, f1max_threshold(neg_scores, pos_scores)
-> float: the operating threshold maximizing F1 on the same candidate grid the
run metrics use (1-99% quantiles of the pooled scores), with val-good as
negatives and val anomalies as one generic positive class, s >= t as the
rejection rule. Cases with a hand-enumerated F1 argmax (perfect separation,
partial overlap, imbalanced classes) and the loud failures (zero positives,
empty inputs). The returned value is unrounded; rounding stays at the
metric-dict edges."""
import numpy as np

try:
    from pytest import raises
except ModuleNotFoundError:
    from mini_pytest import raises

from evaluation import f1max_threshold


def achieved_f1(neg, pos, thr):
    y = np.r_[np.zeros(len(neg)), np.ones(len(pos))]
    s = np.r_[neg, pos]
    tp = ((s >= thr) & (y == 1)).sum()
    fp = ((s >= thr) & (y == 0)).sum()
    prec = tp / (tp + fp)
    rec = tp / len(pos)
    return 2 * prec * rec / (prec + rec)


def test_perfect_separation_returns_threshold_with_f1_one():
    neg = np.array([0.1, 0.2, 0.3, 0.4])
    pos = np.array([0.6, 0.7, 0.8, 0.9])
    thr = f1max_threshold(neg, pos)
    assert isinstance(thr, float)
    assert 0.4 < thr <= 0.6
    assert achieved_f1(neg, pos, thr) == 1.0


def test_partial_overlap_returns_threshold_at_hand_enumerated_f1_max():
    neg = np.array([0.05, 0.1, 0.2, 0.3, 0.75])
    pos = np.array([0.55, 0.6, 0.65, 0.9])
    thr = f1max_threshold(neg, pos)
    assert 0.3 < thr <= 0.55
    assert abs(achieved_f1(neg, pos, thr) - 8 / 9) < 1e-9


def test_imbalanced_classes_return_threshold_at_hand_enumerated_f1_max():
    neg = np.array([0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45,
                    0.5, 0.6, 0.7])
    pos = np.array([0.65, 0.9])
    thr = f1max_threshold(neg, pos)
    assert 0.6 < thr <= 0.65
    assert abs(achieved_f1(neg, pos, thr) - 0.8) < 1e-9


def test_zero_positives_raise():
    with raises(ValueError, match="positive"):
        f1max_threshold(np.array([0.1, 0.2]), np.array([]))


def test_empty_negatives_raise():
    with raises(ValueError, match="empty"):
        f1max_threshold(np.array([]), np.array([0.5]))


def test_both_empty_raise():
    with raises(ValueError, match="empty"):
        f1max_threshold(np.array([]), np.array([]))
