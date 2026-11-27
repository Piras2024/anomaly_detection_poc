#!/usr/bin/env python3
"""Baseline-recalibration tests: CPU only, hand-built synthetic run frames, no runs.

Black-box through the one new seam, recalibrate_f1max(res) -> dict: one run's
scores DataFrame recalibrated under the F1-max operating rule — val-good as
negatives, ALL scraps as one generic positive class (defect tags ignored),
rejection at s >= t, AUROC over the same pool. Cases with hand-computed
FPR/recall/AUROC at the F1 argmax (perfect separation, partial overlap,
imbalanced classes), the generic-class contract (tag renames change nothing),
the val-only negative pool, the metric-dict rounding house style, and the
loud failures inherited from f1max_threshold (no scraps, no val-good)."""
import numpy as np
import pandas as pd

try:
    from pytest import raises
except ModuleNotFoundError:
    from mini_pytest import raises

from evaluation import recalibrate_f1max


def frame(val_good, scraps, tags=None):
    """Hand-built run frame: val-good rows in the val bucket, scrap rows in
    the test bucket with one defect tag each (default all 'bave')."""
    if tags is None:
        tags = ["bave"] * len(scraps)
    rows = [dict(bucket="val", subset="good", split="val", defect=None,
                 score=s, rel_path=f"val/good/img_{i:03d}.png")
            for i, s in enumerate(val_good)]
    rows += [dict(bucket="test", subset="scrap", split="test", defect=d,
                  score=s, rel_path=f"test/scrap/s{j}.png")
             for j, (d, s) in enumerate(zip(tags, scraps))]
    return pd.DataFrame(rows)


def test_perfect_separation_gate_metrics_are_vacuous_perfect():
    res = frame([0.1, 0.2, 0.3, 0.4], [0.6, 0.7, 0.8, 0.9])
    m = recalibrate_f1max(res)
    assert set(m) == {"threshold", "fpr", "recall", "auroc"}
    assert isinstance(m["threshold"], float)
    assert 0.4 < m["threshold"] <= 0.6
    assert m["fpr"] == 0.0
    assert m["recall"] == 1.0
    assert m["auroc"] == 1.0


def test_partial_overlap_gate_metrics_at_hand_computed_f1_max():
    res = frame([0.05, 0.1, 0.2, 0.3, 0.75], [0.55, 0.6, 0.65, 0.9])
    m = recalibrate_f1max(res)
    assert 0.3 < m["threshold"] <= 0.55
    assert m["fpr"] == round(1 / 5, 4)
    assert m["recall"] == 1.0
    assert m["auroc"] == round(17 / 20, 4)


def test_defect_tags_ignored_scraps_are_one_generic_positive_class():
    res = frame([0.2, 0.4], [0.5, 0.55, 0.15], tags=["bave", "untagged", "graffio"])
    m = recalibrate_f1max(res)
    assert "recall" in m and not any(k.startswith("recall_") for k in m)
    assert 0.4 < m["threshold"] <= 0.5
    assert m["fpr"] == 0.0
    assert m["recall"] == round(2 / 3, 3)
    renamed = frame([0.2, 0.4], [0.5, 0.55, 0.15], tags=["ammaccatura"] * 3)
    assert recalibrate_f1max(renamed) == m


def test_good_outside_the_val_bucket_never_count_as_negatives():
    res = frame([0.1, 0.2, 0.3, 0.4], [0.6, 0.7, 0.8, 0.9])
    train_good = pd.DataFrame([dict(bucket="train", subset="good", split="train",
                                    defect=None, score=0.45,
                                    rel_path="train/good/img_000.png")])
    m = recalibrate_f1max(pd.concat([res, train_good], ignore_index=True))
    assert m == recalibrate_f1max(res)
    assert m["auroc"] == 1.0


def test_metrics_rounded_like_the_run_metrics_dicts():
    res = frame([0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.6, 0.7],
                [0.65, 0.9])
    m = recalibrate_f1max(res)
    assert 0.6 < m["threshold"] <= 0.65
    assert m["fpr"] == round(1 / 13, 4) and m["fpr"] != 1 / 13
    assert m["recall"] == 1.0
    assert m["auroc"] == round(25 / 26, 4) == 0.9615


def test_no_scrap_rows_raise():
    with raises(ValueError, match="positive"):
        recalibrate_f1max(frame([0.1, 0.2, 0.3], []))


def test_no_val_good_rows_raise():
    with raises(ValueError, match="empty"):
        recalibrate_f1max(frame([], [0.6, 0.7]))
