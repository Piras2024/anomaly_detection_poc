#!/usr/bin/env python3
"""Runner gray-split wiring + good-score tail metrics (ticket 06): CPU only,
runner-artifact style (fake block-mean extractor, tiny gray PNGs in temp
dirs, synthetic manifests, no dataset tree, no GPU).

Black-box through the run artifacts and the scoring seam: metrics.json gains
train-good and validation-good p95/p99/max tail metrics for every run
(train-good scored post-fit through score_rows, the accepted extra pass;
validation-good already a by-product of threshold setting); gray_split="tag"
wires the pure split_gray_by_tag into the training-row assembly — acceptable
gray rows join training (and only those, pinned through the bank_path cache
key), the holdout is scored in-run as the gray bucket and reported in its own
diagnostic-only metrics section, and the ammaccatura exclusion surfaces as a
data-QA finding with count and identities in run log + summary. gray_split=
"none" keeps today's artifacts: same scores.csv columns, the whole gray
bucket scored, no gray-split sections."""
import contextlib
import io
import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from seam_testkit import BlockMeanExtractor, write_lr_png
from test_runner_artifacts import GLOBAL_CFG, SCORE_COLUMNS, build_manifest, run_once

import evaluation
import runner
from evaluation import evaluate_run, summary_table, tail_metrics
from patchcore import load_bank
from scoring import score_rows

try:
    from pytest import raises
except ModuleNotFoundError:
    from mini_pytest import raises

FAKE = "fake_block_mean"
TAIL_KEYS = ("train_good_p95", "train_good_p99", "train_good_max",
             "val_good_p95", "val_good_p99", "val_good_max")

# Gray bucket with every verdict class under realistic write-side filenames:
# acceptable (buono) joins training, doubtful (sporco) and the untagged row
# hold out, the ammaccatura row (defect column + tagged-in-good qa flag) is
# the data-QA find that joins neither side.
STEM = "ADRC_AUTO_TrayAR230524155335_Pos7_Area1_ResOK_Scc1_20230524155335"


def gray_rel(tag=None):
    return f"{STEM}_{tag}.png" if tag else f"{STEM}.png"


ACCEPTABLE, DOUBTFUL, UNTAGGED, AMMACCATURA = (gray_rel("buono"), gray_rel("sporco"),
                                               gray_rel(), gray_rel("ammaccatura"))

GRAY_ENTRIES = [
    {"rel_path": ACCEPTABLE, "subset": "borderline", "split": "gray",
     "defect": "none", "qa_flags": "gray_tag"},
    {"rel_path": DOUBTFUL, "subset": "borderline", "split": "gray",
     "defect": "none", "qa_flags": "gray_tag"},
    {"rel_path": UNTAGGED, "subset": "borderline", "split": "gray",
     "defect": "none", "qa_flags": ""},
    {"rel_path": AMMACCATURA, "subset": "borderline", "split": "gray",
     "defect": "ammaccatura", "qa_flags": "defect_tagged_in_good"},
]
BASE_PNGS = [("train_a.png", (0, 0)), ("train_b.png", (255, 255)),
             ("val_a.png", (10, 200)), ("val_b.png", (30, 180)),
             ("scrap_a.png", (0, 255)), ("scrap_b.png", (255, 0))]


def run_gray_once(tmp, run_name, poc=None, gray_entries=GRAY_ENTRIES):
    """One full runner.run() on the run_once world (2 train-good, 2 val-good,
    2 test-scrap) plus a gray bucket carrying every verdict class; returns the
    run_once tuple."""
    root = Path(tmp)
    for rel, (left, right) in BASE_PNGS:
        write_lr_png(root / rel, left=left, right=right)
    for entry in gray_entries:
        write_lr_png(root / entry["rel_path"])
    entries = [{"rel_path": rel, "subset": sub, "split": split, "defect": defect}
               for rel, sub, split, defect in [
                   ("train_a.png", "good", "train", "none"),
                   ("train_b.png", "good", "train", "none"),
                   ("val_a.png", "good", "val", "none"),
                   ("val_b.png", "good", "val", "none"),
                   ("scrap_a.png", "scrap", "test", "foro"),
                   ("scrap_b.png", "scrap", "test", "foro")]] + list(gray_entries)
    manifest = build_manifest(entries)
    banks, run_dir = root / "banks", root / run_name
    old = runner.PatchFeatureExtractor
    runner.PatchFeatureExtractor = BlockMeanExtractor
    try:
        runner.run("forate", run_name, GLOBAL_CFG, manifest, {}, root=root,
                   run_dir=run_dir, banks_dir=banks,
                   poc=poc or runner.PocConfig(backbone=FAKE), keep_maps=10)
    finally:
        runner.PatchFeatureExtractor = old
    return root, manifest, banks, run_dir


def test_holdout_is_scored_in_its_own_section_and_out_of_go_no_go():
    study = runner.PocConfig(backbone=FAKE, gray_split="tag")
    with tempfile.TemporaryDirectory() as d:
        _, _, _, run_dir = run_gray_once(d, "tagrun", poc=study)
        res = pd.read_csv(run_dir / "scores.csv")
        assert list(res.columns) == SCORE_COLUMNS
        holdout = res[res.bucket == "gray"]
        assert list(holdout.rel_path) == [DOUBTFUL, UNTAGGED]
        scored = set(res.rel_path)
        assert ACCEPTABLE not in scored and AMMACCATURA not in scored

        section = saved_metrics(run_dir)["gray_holdout"]
        assert section["n"] == 2
        assert {k: section[k] for k in ("p95", "p99", "max")} == tail_of(holdout.score)

        # diagnostic-only: every go/no-go and score metric is exactly the
        # val/test-only arithmetic — the holdout rows contribute nothing
        # (latency_ms aggregates are over all scored rows; the latency rule
        # itself is untouched)
        metrics = saved_metrics(run_dir)
        gated = {k: v for k, v in evaluate_run(res[res.bucket != "gray"], 0.02).items()
                 if not k.endswith("_ms")}
        assert {k: metrics[k] for k in gated} == gated


def test_tag_split_trains_on_the_acceptable_gray_rows_and_only_those():
    study = runner.PocConfig(backbone=FAKE, gray_split="tag")
    with tempfile.TemporaryDirectory() as d:
        _, _, banks, run_dir = run_gray_once(d, "tagrun", poc=study)
        cfg_json = saved_config(run_dir)
        baseline_train = ["train_a.png", "train_b.png"]
        grown = baseline_train + [ACCEPTABLE]
        # the bank cache key pins the exact training row set (runner hashes the
        # sorted rel_paths of the rows its fit loader consumed)
        assert cfg_json["bank"] == runner.bank_path(
            banks, "forate", "tagrun", grown, cfg_json["recipe"]).name
        assert cfg_json["bank"] != runner.bank_path(
            banks, "forate", "tagrun", baseline_train, cfg_json["recipe"]).name
        assert cfg_json["bank"] != runner.bank_path(
            banks, "forate", "tagrun", baseline_train + [ACCEPTABLE, DOUBTFUL],
            cfg_json["recipe"]).name
        assert (banks / cfg_json["bank"]).exists()


def saved_config(run_dir):
    with open(Path(run_dir) / "config.json") as f:
        return json.load(f)


def saved_metrics(run_dir):
    with open(Path(run_dir) / "metrics.json") as f:
        return json.load(f)


def tail_of(scores):
    """Independent tail arithmetic on a score sequence: the p95/p99/max dict
    rounded the way the metric dicts round (4 decimals)."""
    s = np.asarray(list(scores), dtype=float)
    return {"p95": round(float(np.quantile(s, 0.95)), 4),
            "p99": round(float(np.quantile(s, 0.99)), 4),
            "max": round(float(np.max(s)), 4)}


def test_every_run_reports_train_and_val_good_tail_metrics():
    with tempfile.TemporaryDirectory() as d:
        root, manifest, banks, run_dir = run_once(d, "global", GLOBAL_CFG)
        metrics = saved_metrics(run_dir)
        for key in TAIL_KEYS:
            assert key in metrics, f"missing tail metric {key}"

        res = pd.read_csv(run_dir / "scores.csv")
        val = res[(res.bucket == "val") & (res.subset == "good")].score
        assert {f"val_good_{k}": v for k, v in tail_of(val).items()} == {
            k: metrics[k] for k in TAIL_KEYS[3:]}

        cfg_json = saved_config(run_dir)
        bank = load_bank(banks / cfg_json["bank"], expected_recipe=cfg_json["recipe"])
        train_rows = manifest[manifest.split == "train"].reset_index(drop=True)
        recs = score_rows(train_rows, root, BlockMeanExtractor(), bank, GLOBAL_CFG,
                          runner.PocConfig(backbone=FAKE))
        assert {f"train_good_{k}": v for k, v in tail_of(r["score"] for r in recs).items()} == {
            k: metrics[k] for k in TAIL_KEYS[:3]}


def test_tail_metrics_round_like_the_metric_dicts_and_raise_on_empty():
    assert tail_metrics([1.0, 2.0, 3.0, 4.0]) == {"p95": 3.85, "p99": 3.97, "max": 4.0}
    with raises(ValueError, match="empty"):
        tail_metrics([])


def test_tail_keys_match_the_shared_constants():
    # the runner's metrics.json tail keys and the report's columns quote the
    # evaluation constants: one definition, this literal is the cross-check
    assert TAIL_KEYS == evaluation.TRAIN_GOOD_TAILS + evaluation.VAL_GOOD_TAILS


def test_tail_columns_flow_into_the_cross_run_summary_table():
    with tempfile.TemporaryDirectory() as d:
        root, _, _, _ = run_once(d, "global", GLOBAL_CFG)
        df = summary_table(root)
        assert all(k in df.columns for k in TAIL_KEYS)


def test_ammaccatura_exclusion_surfaced_in_run_log_and_summary():
    study = runner.PocConfig(backbone=FAKE, gray_split="tag")
    with tempfile.TemporaryDirectory() as d:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            _, _, _, run_dir = run_gray_once(d, "tagrun", poc=study)
        log = buf.getvalue()
        finding = saved_metrics(run_dir)["gray_excluded"]
        assert finding == {"n": 1, "defects": ["ammaccatura"], "paths": [AMMACCATURA]}
        assert "data-QA finding" in log
        assert "ammaccatura" in log and AMMACCATURA in log


def test_gray_split_none_keeps_todays_artifacts():
    with tempfile.TemporaryDirectory() as d:
        _, _, _, run_dir = run_gray_once(d, "nonerun")
        res = pd.read_csv(run_dir / "scores.csv")
        assert list(res.columns) == SCORE_COLUMNS
        gray = res[res.bucket == "gray"]
        assert sorted(gray.rel_path) == sorted([ACCEPTABLE, DOUBTFUL, UNTAGGED, AMMACCATURA])
        metrics = saved_metrics(run_dir)
        assert "gray_holdout" not in metrics and "gray_excluded" not in metrics
        assert set(metrics) == {"condition", "config", "threshold", "fpr", "auroc",
                                "f1_max", "median_ms", "p95_ms", "recall_foro", *TAIL_KEYS}


def test_tag_split_with_empty_holdout_reports_an_empty_section():
    study = runner.PocConfig(backbone=FAKE, gray_split="tag")
    with tempfile.TemporaryDirectory() as d:
        _, _, _, run_dir = run_gray_once(
            d, "tagrun", poc=study, gray_entries=GRAY_ENTRIES[:1] + GRAY_ENTRIES[3:])
        res = pd.read_csv(run_dir / "scores.csv")
        assert set(res.bucket) == {"val", "test"}
        metrics = saved_metrics(run_dir)
        assert metrics["gray_holdout"] == {"n": 0, "p95": None, "p99": None, "max": None}
        assert metrics["gray_excluded"]["n"] == 1
        assert metrics["gray_excluded"]["paths"] == [AMMACCATURA]
