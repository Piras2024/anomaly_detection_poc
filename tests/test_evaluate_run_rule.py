#!/usr/bin/env python3
"""evaluate_run / resb_sensitivity / gray_zone_report regression and rule tests:
CPU only, hand-built synthetic frames, no runs, no dataset.

Characterization snapshots recorded from the pre-refactor implementation pin the
default (quantile-rule) outputs bit-identically — same keys, same values, same
rounding — across the switch to the shared threshold() function. The rank rule
is opt-in per call: threshold/fpr/recalls derive from the k-th-highest
threshold with empirical-FPR arithmetic k/n while every other key behaves
identically; unknown rules and empty validation-good raise loudly through the
shared function instead of silently producing a NaN threshold. plots.
score_distributions' dashed display threshold is pinned to a hand-computed
quantile on a known array."""
import matplotlib
matplotlib.use("Agg")

import numpy as np
import pandas as pd

try:
    from pytest import raises
except ModuleNotFoundError:
    from mini_pytest import raises

from evaluation import evaluate_run, gray_zone_report, resb_sensitivity
from plots import score_distributions


def scores_frame():
    """Hand-built run frame: 213 val-good rows (scores 1..213, first warm-up
    latency NaN), 8 scrap rows in two defect families (one foratura score at
    208.9 between thr_all and thr_clean), 3 gray rows."""
    rows = []
    for i in range(213):
        rows.append(dict(bucket="val", subset="good", split="val",
                         defect=None, score=float(i + 1),
                         rel_path=f"val/good/img_{i:03d}.png",
                         latency_ms=np.nan if i == 0 else 10.0 + (i % 5) * 2.5))
    scrap = [("foratura", 40.0), ("foratura", 150.0), ("foratura", 208.9),
             ("foratura", 260.0), ("sgrossatura", 10.0), ("sgrossatura", 100.0),
             ("sgrossatura", 300.0), ("sgrossatura", 305.0)]
    for j, (d, s) in enumerate(scrap):
        rows.append(dict(bucket="test", subset="scrap", split="test",
                         defect=d, score=s, rel_path=f"test/scrap/s{j}.png",
                         latency_ms=30.0 + j * 5))
    for s, p in [(100.0, "gray/g1.png"), (220.0, "gray/g2.png"), (180.0, "gray/g3.png")]:
        rows.append(dict(bucket="test", subset="good", split="gray",
                         defect=None, score=s, rel_path=p, latency_ms=np.nan))
    return pd.DataFrame(rows)


def manifest_frame():
    """Small manifest carrying rel_path + res_code: ten B1 rows, one lowercase
    b2 row (the str.upper path), one val row missing entirely (na=False)."""
    codes = {f"val/good/img_{i:03d}.png": ("B1" if i < 10 else "b2" if i == 10 else "OK")
             for i in range(212)}
    return pd.DataFrame({"rel_path": list(codes), "res_code": list(codes.values())})


EVAL_SNAPSHOT = {'threshold': 208.76, 'fpr': 0.0235, 'auroc': 0.6719, 'f1_max': 0.5455,
                 'median_ms': 15.0, 'p95_ms': 20.0, 'recall_foratura': 0.5,
                 'recall_sgrossatura': 0.5}
RESB_SNAPSHOT = {'n_resb': 11, 'thr_all': 208.76, 'thr_clean': 208.98,
                 'fpr_all': 0.023474178403755867, 'fpr_clean': 0.024752475247524754,
                 'recall': {'foratura': (0.5, 0.25), 'sgrossatura': (0.5, 0.5)}}
GRAY_SNAPSHOT = {'total': 3, 'flagged': 1, 'threshold': 208.76, 'paths': ['g2.png']}


def test_default_output_matches_recorded_snapshot():
    assert evaluate_run(scores_frame(), 0.02) == EVAL_SNAPSHOT


def test_resb_sensitivity_matches_recorded_snapshot():
    assert resb_sensitivity(scores_frame(), 0.02, manifest_frame()) == RESB_SNAPSHOT


def test_gray_zone_report_matches_recorded_snapshot():
    assert gray_zone_report(scores_frame(), 0.02) == GRAY_SNAPSHOT


def test_gray_zone_report_returns_none_without_gray_split():
    res = scores_frame()
    res = res[res.split != "gray"]
    assert gray_zone_report(res, 0.02) is None


def test_gray_zone_report_explicit_threshold_used_directly():
    rep = gray_zone_report(scores_frame(), threshold=150.0)
    assert rep == {"total": 3, "flagged": 2, "threshold": 150.0,
                   "paths": ["g2.png", "g3.png"]}


def test_gray_zone_report_explicit_threshold_skips_the_quantile_rule():
    res = scores_frame()
    res = res[res.bucket != "val"]  # no val-good: the quantile rule would raise
    rep = gray_zone_report(res, threshold=150.0)
    assert rep["flagged"] == 2 and rep["threshold"] == 150.0


def test_rank_rule_opt_in_matches_empirical_fpr_arithmetic():
    q = evaluate_run(scores_frame(), 0.02)
    r = evaluate_run(scores_frame(), 0.02, rule="rank")
    assert r["threshold"] == 210.0
    assert r["fpr"] == round(4 / 213, 4)
    assert r["recall_foratura"] == 0.25
    assert r["recall_sgrossatura"] == 0.5
    shared = {k: v for k, v in q.items()
              if k not in ("threshold", "fpr") and not k.startswith("recall_")}
    assert {k: r[k] for k in shared} == shared


def test_unknown_rule_raises():
    with raises(ValueError, match="rule"):
        evaluate_run(scores_frame(), 0.02, rule="median")


def test_resb_sensitivity_empty_val_good_raises():
    res = scores_frame()
    res = res[res.bucket != "val"]
    with raises(ValueError, match="empty"):
        resb_sensitivity(res, 0.02, manifest_frame())


def test_resb_sensitivity_all_resb_val_good_raises():
    paths = [f"val/good/img_{i:03d}.png" for i in range(213)]
    manifest = pd.DataFrame({"rel_path": paths, "res_code": ["B9"] * len(paths)})
    with raises(ValueError, match="empty"):
        resb_sensitivity(scores_frame(), 0.02, manifest)


def test_gray_zone_report_empty_val_good_raises():
    res = scores_frame()
    res = res[res.bucket != "val"]
    with raises(ValueError, match="empty"):
        gray_zone_report(res, 0.02)


def plot_frame():
    """Val-good scores 1..51: (n - 1) * 0.98 = 49 is an exact quantile index,
    so the displayed threshold is exactly 50.0 with no interpolation."""
    rows = [dict(bucket="val", subset="good", score=float(i + 1)) for i in range(51)]
    rows += [dict(bucket="test", subset="scrap", score=s) for s in [2.0, 12.0, 60.0]]
    return pd.DataFrame(rows)


def test_score_distributions_dashed_line_at_hand_computed_threshold():
    fig = score_distributions([("run-a", plot_frame())])
    lines = [ln for ax in fig.axes for ln in ax.get_lines()]
    assert [ln.get_xdata()[0] for ln in lines] == [50.0]
