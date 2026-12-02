#!/usr/bin/env python3
"""Operating-point metric helper tests (operating_metrics, family_f1,
group_labels, false_positives, false_negatives): CPU only, synthetic score
arrays, no dataset, no files, no mock frames.

Black-box through the five seams the notebooks import; the notebook
conventions are the observable contract — recall over ALL scrap (untagged
included), fp = validation-good at or above the threshold (pooled-negative
convention), rejection at s >= t, rec NaN on an empty scrap pool, F1 = 0.0
(never NaN) at zero alarms or zero rejects, metric rounding to 3 decimals,
the group mapping for every (bucket, subset) pair, FP descending / FN
ascending reading order, and outputs independent of the incoming frame's
row order."""
import numpy as np
import pandas as pd

from evaluation import family_f1, false_negatives, false_positives, group_labels, operating_metrics


def test_operating_metrics_round_to_three_decimals():
    scrap = np.array([0.1, 0.2, 0.6])   # tp = 1 of 3
    val = np.array([0.7])               # fp = 1
    assert operating_metrics(scrap, val, 0.5) == {"rec_scrap": 0.333, "prec": 0.5, "f1": 0.4}


def test_family_f1_rounds_to_three_decimals():
    val = np.array([0.7])               # fp = 1, shared with the other families
    fam = np.array([0.6, 0.1, 0.2])     # tp = 1 of 3
    assert family_f1(fam, val, 0.5) == 0.4


def test_rec_scrap_includes_untagged():
    res = pd.DataFrame({
        "bucket": ["val", "test", "test", "test"],
        "subset": ["good", "scrap", "scrap", "scrap"],
        "defect": [None, "ammaccatura", "bave", "untagged"],
        "score": [0.5, 0.9, 0.1, 0.8],
    })
    val = res[res.bucket == "val"].score
    scrap = res[res.subset == "scrap"].score   # all scrap, untagged included
    m = operating_metrics(scrap, val, 0.5)
    assert m == {"rec_scrap": round(2 / 3, 3), "prec": round(2 / 3, 3), "f1": round(2 / 3, 3)}


def test_family_f1_shares_fp_across_families():
    val = np.array([0.6, 0.15])      # fp = 1 above thr, the same pool for both calls
    thr = 0.5
    bave = np.array([0.7, 0.2])      # tp = 1 of 2
    graffio = np.array([0.7, 0.8])   # tp = 2 of 2, same fp
    assert family_f1(bave, val, thr) == 0.5          # prec 1/2, rec 1/2
    assert family_f1(graffio, val, thr) == 0.8       # prec 2/3, rec 1


def test_zero_alarms_give_f1_zero_never_nan():
    scrap = np.array([0.1, 0.2, 0.3])
    m = operating_metrics(scrap, np.array([0.4, 0.6]), 0.5)   # tp = 0, fp = 1
    assert m == {"rec_scrap": 0.0, "prec": 0.0, "f1": 0.0}
    m = operating_metrics(scrap, np.array([0.4, 0.35]), 0.5)  # zero alarms, zero rejects
    assert m["f1"] == 0.0
    assert np.isnan(m["prec"])   # the notebook convention: prec stays NaN on an empty pool
    assert family_f1(scrap, np.array([0.4, 0.6]), 0.5) == 0.0
    assert family_f1(scrap, np.array([0.4, 0.35]), 0.5) == 0.0


def test_empty_scrap_pool_recall_is_nan_and_f1_zero():
    m = operating_metrics(np.array([]), np.array([0.9, 0.1]), 0.5)
    assert np.isnan(m["rec_scrap"])
    assert m["f1"] == 0.0 and m["prec"] == 0.0
    assert family_f1(np.array([]), np.array([0.9]), 0.5) == 0.0


def test_rejection_rule_is_score_ge_threshold():
    m = operating_metrics(np.array([0.5, 0.1]), np.array([0.5]), 0.5)
    assert m == {"rec_scrap": 0.5, "prec": 0.5, "f1": 0.5}   # score == threshold rejects


def test_group_labels_map_every_bucket_subset_pair():
    res = pd.DataFrame({
        "bucket": ["val", "val", "test", "test", "gray", "gray"],
        "subset": ["good", "scrap", "scrap", "good", "good", "scrap"],
        "defect": [None, "bave", "graffio", None, None, "bave"],
        "score": [0.1, 0.9, 0.8, 0.2, 0.3, 0.7],
    }, index=[7, 3, 5, 1, 9, 2])   # a shuffled index: labels align to it
    labels = group_labels(res)
    assert list(labels.index) == list(res.index)
    assert list(labels) == ["good(val)", "bave", "graffio", "gray", "gray", "bave"]
    res["group"] = labels   # the notebook assignment, index-aligned
    assert (res.group == labels).all()


def test_false_positives_pick_only_val_good_descending():
    res = pd.DataFrame({
        "bucket": ["val", "val", "val", "test", "test", "gray"],
        "subset": ["good", "good", "good", "scrap", "good", "good"],
        "defect": [None, None, None, "bave", None, None],
        "masked_max": [0.6, 0.9, 0.2, 0.95, 0.8, 0.99],
        "rel_path": ["v1", "v2", "v3", "t1", "tg1", "g1"],
    })
    fp = false_positives(res, "masked_max", 0.5)
    assert list(fp.rel_path) == ["v2", "v1"]   # val-good above threshold, loudest first
    assert list(fp["masked_max"]) == [0.9, 0.6]


def test_false_negatives_pick_only_test_scrap_ascending():
    res = pd.DataFrame({
        "bucket": ["test", "test", "test", "test", "val", "gray", "test"],
        "subset": ["scrap", "scrap", "scrap", "good", "scrap", "scrap", "scrap"],
        "defect": ["bave", "graffio", "ammaccatura", None, "bave", "bave", "bave"],
        "masked_max": [0.3, 0.1, 0.2, 0.05, 0.05, 0.05, 0.5],
        "rel_path": ["t1", "t2", "t3", "tg1", "v1", "g1", "t4"],
    })
    fn = false_negatives(res, "masked_max", 0.5)
    assert list(fn.rel_path) == ["t2", "t3", "t1"]   # most severe miss first, ascending
    assert "t4" not in list(fn.rel_path)             # score == threshold is not a miss


def test_outputs_do_not_depend_on_frame_row_order():
    rng = np.random.default_rng(7)
    n_val, n_scrap = 40, 25
    grid = rng.choice(np.arange(1, 1001), size=n_val + n_scrap, replace=False) / 1000
    res = pd.DataFrame({
        "bucket": ["val"] * n_val + ["test"] * n_scrap,
        "subset": ["good"] * n_val + ["scrap"] * n_scrap,
        "defect": [None] * n_val + rng.choice(["bave", "graffio", "untagged"], n_scrap).tolist(),
        "score": grid,
        "rel_path": [f"r{i}" for i in range(n_val + n_scrap)],
    })
    base_m = operating_metrics(res[res.subset == "scrap"].score,
                               res[res.subset == "good"].score, 0.5)
    base_fp = list(false_positives(res, "score", 0.5).rel_path)
    base_fn = list(false_negatives(res, "score", 0.5).rel_path)
    shuffled = res.sample(frac=1.0, random_state=3)
    assert operating_metrics(shuffled[shuffled.subset == "scrap"].score,
                             shuffled[shuffled.subset == "good"].score, 0.5) == base_m
    assert list(false_positives(shuffled, "score", 0.5).rel_path) == base_fp
    assert list(false_negatives(shuffled, "score", 0.5).rel_path) == base_fn
