#!/usr/bin/env python3
"""prep_grid Δ-table tests: CPU only, synthetic run dirs in temp dirs —
no dataset tree, no GPU, no real runs.

Two seams, black-box:

- run_row(run_dir, fpr_target=0.05) reads one run dir's metrics.json + scores.csv
  into one Δ-table row: the metric-dict absolutes (the metrics.json fpr
  labelled fpr_gonogo — the go/no-go FPR at the study's PocConfig.fpr_target)
  plus the FPR recomputed from scores.csv at fpr_target, labelled after its
  target (fpr_0.05 at the default) so the column is self-describing
  (evaluation.threshold on the validation-good scores — the
  night_results.ipynb leaderboard convention).
- delta_table(rows) composes the per-condition table: the first row is the
  anchor, every other row carries its deltas against it.

The worked example pins the 5%-FPR recompute on hand-computed literals, not a
recompute: 95 zeros + 5 ones of validation-good scores put the 5% quantile
threshold at exactly 0.05 and the empirical FPR at it at exactly 0.05.
"""
import json
import tempfile
from contextlib import contextmanager
from pathlib import Path

import pandas as pd

try:
    from pytest import raises
except ModuleNotFoundError:
    from mini_pytest import raises

from evaluation import latest_run_dir

import prep_grid

ANCHOR_METRICS = {"condition": "forate", "config": "c6", "threshold": 0.5123,
                  "fpr": 0.02, "auroc": 0.897, "f1_max": 0.85,
                  "median_ms": 12.0, "p95_ms": 14.0,
                  "recall_bave": 0.08, "recall_ammaccatura": 0.3,
                  "train_good_p95": 0.1, "train_good_p99": 0.2, "train_good_max": 0.3,
                  "val_good_p95": 0.11, "val_good_p99": 0.21, "val_good_max": 0.31}
VAL_GOOD = [0.0] * 95 + [1.0] * 5
SCRAP = [("bave", 0.9), ("ammaccatura", 0.2), ("graffio", 0.7)]


def write_run_dir(root, stamp, condition, config, metrics, val_scores, scrap):
    """One synthetic run dir: metrics.json + scores.csv in the columns
    runner.run writes (condition/config/bucket/subset/split/defect/rel_path/
    score/latency_ms), val-good and scrap rows only — the two pools the
    Δ-table reads."""
    d = Path(root) / f"{stamp}_{condition}_{config}"
    d.mkdir(parents=True)
    rows = []
    for i, s in enumerate(val_scores):
        rows.append({"condition": condition, "config": config, "bucket": "val",
                     "subset": "good", "split": "val", "defect": "good",
                     "rel_path": f"good/{i:03d}.png", "score": s, "latency_ms": 10.0})
    for i, (defect, s) in enumerate(scrap):
        rows.append({"condition": condition, "config": config, "bucket": "test",
                     "subset": "scrap", "split": "test", "defect": defect,
                     "rel_path": f"scrap/{i:03d}.png", "score": s, "latency_ms": 11.0})
    pd.DataFrame(rows).to_csv(d / "scores.csv", index=False)
    with open(d / "metrics.json", "w") as f:
        json.dump(metrics, f)
    return d


@contextmanager
def run_tree(*run_dirs):
    with tempfile.TemporaryDirectory() as tmp:
        for d in run_dirs:
            if d is not None:
                d(Path(tmp))
        yield Path(tmp)


def test_run_row_reads_absolutes_and_recomputes_fpr_at_the_5pct_threshold():
    with tempfile.TemporaryDirectory() as tmp:
        d = write_run_dir(tmp, "20261130_120000", "forate", "c6",
                          ANCHOR_METRICS, VAL_GOOD, SCRAP)
        assert prep_grid.run_row(d) == {
            "config": "c6", "auroc": 0.897, "fpr_gonogo": 0.02, "fpr_0.05": 0.05,
            "recall_ammaccatura": 0.3, "recall_bave": 0.08}


def test_run_row_labels_the_recomputed_fpr_after_its_target():
    # the recomputed column is named after fpr_target, never hardcoded: a run
    # at a different target names its column after that target, while the
    # metrics.json fpr keeps its own honest label (the go/no-go target's FPR).
    with tempfile.TemporaryDirectory() as tmp:
        d = write_run_dir(tmp, "20261130_120000", "forate", "c6",
                          ANCHOR_METRICS, VAL_GOOD, SCRAP)
        row = prep_grid.run_row(d, fpr_target=0.02)
        assert row["fpr_0.02"] == 0.05
        assert "fpr_0.05" not in row
        assert row["fpr_gonogo"] == 0.02


def test_delta_table_deltas_against_the_anchor_row():
    anchor = {"config": "c6", "auroc": 0.8977, "fpr_gonogo": 0.0235,
              "fpr_0.05": 0.0521,
              "recall_bave": 0.08, "recall_ammaccatura": 0.3}
    arm = {"config": "c6-pvclahe", "auroc": 0.9123, "fpr_gonogo": 0.019,
           "fpr_0.05": 0.0489,
           "recall_bave": 0.126, "recall_ammaccatura": 0.4, "recall_graffio": 0.55}
    df = prep_grid.delta_table([anchor, arm])
    assert list(df.columns) == ["config", "auroc", "fpr_gonogo", "fpr_0.05",
                                "recall_ammaccatura", "recall_bave", "recall_graffio",
                                "d_auroc", "d_fpr_gonogo", "d_fpr_0.05",
                                "d_recall_ammaccatura", "d_recall_bave", "d_recall_graffio"]
    a, r = df.iloc[0], df.iloc[1]
    assert a["config"] == "c6" and r["config"] == "c6-pvclahe"
    assert r["d_auroc"] == 0.0146 and a["d_auroc"] == 0.0
    assert r["d_fpr_gonogo"] == -0.0045 and r["d_fpr_0.05"] == -0.0032
    assert r["d_recall_bave"] == 0.046 and r["d_recall_ammaccatura"] == 0.1
    assert pd.isna(a["recall_graffio"]) and pd.isna(a["d_recall_graffio"])
    assert r["recall_graffio"] == 0.55


def test_run_row_raises_on_a_scores_csv_without_validation_good():
    with tempfile.TemporaryDirectory() as tmp:
        d = write_run_dir(tmp, "20261130_120000", "forate", "c6",
                          ANCHOR_METRICS, [], SCRAP)
        with raises(ValueError, match="empty validation-good"):
            prep_grid.run_row(d)


def test_arm_names_never_confuse_latest_run_dir_matching():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        plan = {entry["name"]: stamp for stamp, (entry, _) in
                enumerate(prep_grid.condition_plan("forate"), start=1)}
        for config, i in plan.items():
            (root / f"20261130_0000{i:02d}_forate_{config}").mkdir()
        for historical in ("c6geo", "c6var0", "c6L123", "c5"):
            (root / f"20261126_090000_forate_{historical}").mkdir()
        assert latest_run_dir(root, "forate", "c6") == root / "20261130_000001_forate_c6"
        for config, i in plan.items():
            if config == "c6":
                continue
            assert latest_run_dir(root, "forate", config) == \
                root / f"20261130_0000{i:02d}_forate_{config}"
