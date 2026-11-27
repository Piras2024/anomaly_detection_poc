#!/usr/bin/env python3
"""Merged go/no-go tests: CPU only, hand-built synthetic score frames, no runs,
no dataset.

Black-box through the one new seam, merged_go_no_go(res, merged_threshold,
baselines) -> dict: the merged run's scores (carrying the source_condition
column the notebook keeps) judged at the merged F1-max operating threshold
against the recalibrated per-condition baselines. Per source condition, FPR on
that condition's merged val-good and generic recall over that condition's
scraps must be not worse than the baseline (each verdict with its observed
value and the baseline alongside); the explicit success criterion compares the
merged image AUROC — val-good negatives vs all-scraps positives, the same
definition as the baselines' — with the best per-condition baseline AUROC
within ~0.02; the overall verdict is GO only when everything passes, else
NO-GO. Anomalies are one generic class: no per-defect recall anywhere."""
import pandas as pd

try:
    from pytest import raises
except ModuleNotFoundError:
    from mini_pytest import raises

from evaluation import merged_go_no_go


def merged_frame(forate_good, forate_scrap, non_good, non_scrap):
    """Hand-built merged run frame: val-good rows in the val bucket, scrap rows
    in the test bucket, source_condition naming the study each row came from."""
    rows = []
    for cond, goods, scraps in (("forate", forate_good, forate_scrap),
                                ("non_forate", non_good, non_scrap)):
        rows += [dict(bucket="val", subset="good", split="val", defect=None,
                      score=s, source_condition=cond,
                      rel_path=f"{cond}/val/g{i}.png")
                 for i, s in enumerate(goods)]
        rows += [dict(bucket="test", subset="scrap", split="test", defect="bave",
                      score=s, source_condition=cond,
                      rel_path=f"{cond}/test/s{j}.png")
                 for j, s in enumerate(scraps)]
    return pd.DataFrame(rows)


PERFECT_BASELINES = {"forate": {"threshold": 0.5, "fpr": 0.5, "recall": 0.5, "auroc": 0.75},
                     "non_forate": {"threshold": 0.5, "fpr": 0.0, "recall": 1.0, "auroc": 1.0}}


def test_go_when_every_per_condition_and_success_verdict_passes():
    res = merged_frame([0.1, 0.3], [0.5, 0.7], [0.1, 0.2, 0.3, 0.35], [0.5, 0.9])
    v = merged_go_no_go(res, 0.4, PERFECT_BASELINES)
    assert set(v) == {"per_condition", "success", "verdict"}
    assert v["verdict"] == "GO"
    f = v["per_condition"]["forate"]
    assert f["fpr"] == {"verdict": "PASS", "observed": 0.0, "baseline": 0.5}
    assert f["recall"] == {"verdict": "PASS", "observed": 1.0, "baseline": 0.5}
    n = v["per_condition"]["non_forate"]
    assert n["fpr"] == {"verdict": "PASS", "observed": 0.0, "baseline": 0.0}  # a tie is not worse
    assert n["recall"] == {"verdict": "PASS", "observed": 1.0, "baseline": 1.0}
    assert v["success"] == {"verdict": "PASS", "observed": 1.0, "baseline": 1.0}


def test_no_go_when_one_condition_fpr_degrades():
    # non_forate val-good 0.45 sits above the merged threshold: FPR 0.25 > 0.0,
    # while the pooled AUROC keeps its perfect separation (success still PASS).
    res = merged_frame([0.1, 0.3], [0.5, 0.7], [0.45, 0.1, 0.2, 0.3], [0.5, 0.9])
    v = merged_go_no_go(res, 0.4, PERFECT_BASELINES)
    n = v["per_condition"]["non_forate"]
    assert n["fpr"] == {"verdict": "FAIL", "observed": 0.25, "baseline": 0.0}
    assert v["success"]["verdict"] == "PASS"
    assert v["verdict"] == "NO-GO"


def test_no_go_when_the_success_criterion_fails():
    # Pooled AUROC by hand: neg [0.1, 0.4, 0.2, 0.3] vs pos [0.15, 0.35, 0.45,
    # 0.5] wins 12 of 16 pairs -> 0.75, short of 1.0 - 0.02; per-condition FPR
    # (0 <= 1.0) and recall (0 >= 0.0) all pass, so only the criterion fails.
    bases = {"forate": {"threshold": 0.5, "fpr": 1.0, "recall": 0.0, "auroc": 1.0},
             "non_forate": {"threshold": 0.5, "fpr": 1.0, "recall": 0.0, "auroc": 1.0}}
    res = merged_frame([0.1, 0.4], [0.15, 0.35], [0.2, 0.3], [0.45, 0.5])
    v = merged_go_no_go(res, 0.55, bases)
    assert v["success"] == {"verdict": "FAIL", "observed": 0.75, "baseline": 1.0}
    assert all(c["fpr"]["verdict"] == "PASS" and c["recall"]["verdict"] == "PASS"
               for c in v["per_condition"].values())
    assert v["verdict"] == "NO-GO"


def test_anomalies_are_one_generic_class_no_per_defect_recall_anywhere():
    res = merged_frame([0.1, 0.3], [0.5, 0.7], [0.1, 0.2, 0.3, 0.35], [0.5, 0.9])
    v = merged_go_no_go(res, 0.4, PERFECT_BASELINES)
    assert set(v["per_condition"]) == {"forate", "non_forate"}  # every baseline judged
    assert all(set(c) == {"fpr", "recall"} for c in v["per_condition"].values())


def test_observed_values_rounded_like_the_metric_dicts():
    res = merged_frame([0.1, 0.3], [0.5, 0.7, 0.2], [0.1, 0.2, 0.3, 0.4], [0.5, 0.9])
    v = merged_go_no_go(res, 0.4, {"forate": {"threshold": 0.5, "fpr": 0.5,
                                              "recall": 0.5, "auroc": 0.0},
                                   "non_forate": {"threshold": 0.5, "fpr": 0.0,
                                                  "recall": 1.0, "auroc": 1.0}})
    assert v["per_condition"]["forate"]["recall"]["observed"] == round(2 / 3, 3)
    assert v["success"]["observed"] == round(26.5 / 30, 4)  # 6 val-good vs 5 scraps by hand


def test_empty_pool_for_a_baseline_condition_raises_loudly():
    res = merged_frame([0.1, 0.3], [0.5, 0.7], [0.1, 0.2], [])
    with raises(ValueError, match="non_forate"):
        merged_go_no_go(res, 0.4, PERFECT_BASELINES)


def test_no_baselines_raises_loudly():
    res = merged_frame([0.1, 0.3], [0.5, 0.7], [0.1, 0.2], [0.5, 0.9])
    with raises(ValueError, match="no baselines"):
        merged_go_no_go(res, 0.4, {})
