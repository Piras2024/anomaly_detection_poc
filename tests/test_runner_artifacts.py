#!/usr/bin/env python3
"""Runner-artifact characterization tests: runner.run() end to end on CPU with
a fake extractor, tiny synthetic banks and tiny gray PNGs in temp dirs. The
run artifacts must match the scoring seam's own records: scores.csv columns
and score values equal through score_rows, maps.npz/maps_index.json content
(full working-resolution map; float16; no keep_maps sampling below the sample
size), config.json keys unchanged, and the first scored image of every bucket
warmup (NaN latency). No GPU, no dataset tree, no internal-helper inspection.
(Tiled design entries fail loudly before any run dir — see
test_runner_coreset_mode.)"""
import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

import runner
from patchcore import load_bank
from scoring import score_rows
from seam_testkit import BlockMeanExtractor, write_lr_png

SCORE_COLUMNS = ["condition", "config", "bucket", "subset", "split", "defect",
                 "rel_path", "score", "latency_ms"]
CONFIG_KEYS = {"condition", "cfg_name", "config", "poc", "force_refit", "bank",
               "recipe", "pipeline_version", "rotation_register"}

GLOBAL_CFG = {"tiling": False, "input_size": 8, "layers": ["layer2"],
              "crop": False, "rotation": False}
TILED_CFG = {"tiling": True, "tile_size": 8, "tile_stride": 8,
             "layers": ["layer2"], "crop": False, "rotation": False}


def build_manifest(entries):
    nan = np.full(len(entries), np.nan)
    return pd.DataFrame({
        "condition": ["forate"] * len(entries),
        "in_poc": [True] * len(entries),
        "subset": [e["subset"] for e in entries],
        "split": [e["split"] for e in entries],
        "frame_clipped": [False] * len(entries),
        "rot_ok": [False] * len(entries),
        "defect": [e["defect"] for e in entries],
        "qa_flags": [e.get("qa_flags", "") for e in entries],
        "rel_path": [e["rel_path"] for e in entries],
        "crop_x": nan, "crop_y": nan, "crop_w": nan,
        "bbox_x": nan, "bbox_y": nan, "bbox_d": nan,
    })


def run_once(tmp, name, cfg, poc=None, run_name="run"):
    """One full runner.run() in a temp world: seven tiny gray PNGs and a
    manifest with 2 train-good, 2 val-good, 2 test-scrap and 1 gray row, the
    extractor swapped for the fake. Returns (root, manifest, banks, run_dir);
    run() takes the final run dir itself (run_design creates the stamped dirs).
    `poc` defaults to the study defaults with the fake backbone; repeated calls
    in one temp world share the bank cache (distinct `run_name`s)."""
    root = Path(tmp)
    for rel, (left, right) in [("train_a.png", (0, 0)), ("train_b.png", (255, 255)),
                               ("val_a.png", (10, 200)), ("val_b.png", (30, 180)),
                               ("scrap_a.png", (0, 255)), ("scrap_b.png", (255, 0)),
                               ("gray_a.png", (60, 60))]:
        write_lr_png(root / rel, left=left, right=right)
    entries = ([dict(rel_path=f"train_{c}.png", subset="good", split="train", defect="none")
                for c in "ab"]
               + [dict(rel_path=f"val_{c}.png", subset="good", split="val", defect="none")
                  for c in "ab"]
               + [dict(rel_path=f"scrap_{c}.png", subset="scrap", split="test", defect="foro")
                  for c in "ab"]
               + [dict(rel_path="gray_a.png", subset="good", split="gray", defect="none")])
    manifest = build_manifest(entries)
    banks, run_dir = root / "banks", root / run_name
    old = runner.PatchFeatureExtractor
    runner.PatchFeatureExtractor = BlockMeanExtractor
    try:
        runner.run("forate", name, cfg, manifest, {}, root=root, run_dir=run_dir,
                   banks_dir=banks, poc=poc or runner.PocConfig(backbone="fake_block_mean"),
                   keep_maps=10)
    finally:
        runner.PatchFeatureExtractor = old
    return root, manifest, banks, run_dir


def assert_artifacts_match_seam(run_dir, banks, root, manifest, cfg):
    with open(run_dir / "config.json") as f:
        cfg_json = json.load(f)
    assert set(cfg_json) == CONFIG_KEYS

    res = pd.read_csv(run_dir / "scores.csv")
    assert list(res.columns) == SCORE_COLUMNS
    assert set(res.bucket) == {"val", "test", "gray"}
    for bucket in ("val", "test", "gray"):
        assert np.isnan(res[res.bucket == bucket].latency_ms.iloc[0])

    bank = load_bank(banks / cfg_json["bank"], expected_recipe=cfg_json["recipe"])
    rows = manifest[manifest.subset == "scrap"].reset_index(drop=True)
    recs = score_rows(rows, root, BlockMeanExtractor(), bank, cfg,
                      runner.PocConfig(backbone="fake_block_mean"))

    test_res = res[res.bucket == "test"].reset_index(drop=True)
    assert list(test_res.rel_path) == list(rows.rel_path)
    for i, rec in enumerate(recs):
        assert test_res.score[i] == rec["score"]

    # Maps contract (robust-pooling era): the sampled test maps plus the
    # top-N val-good maps (worst false positives), test sample first, at the
    # native working resolution.
    val_rows = manifest[(manifest.subset == "good")
                        & (manifest.split == "val")].reset_index(drop=True)
    val_recs = score_rows(val_rows, root, BlockMeanExtractor(), bank, cfg,
                          runner.PocConfig(backbone="fake_block_mean"))
    good_recs = sorted(val_recs, key=lambda r: r["score"],
                       reverse=True)[:runner.GOOD_MAPS_TOP_N]
    map_recs = list(recs) + good_recs

    with open(run_dir / "maps_index.json") as f:
        assert json.load(f) == [rec["row"].rel_path for rec in map_recs]
    npz = np.load(run_dir / "maps.npz")
    assert set(npz.files) == {f"map_{i:03d}" for i in range(len(map_recs))}
    for i, rec in enumerate(map_recs):
        stored = npz[f"map_{i:03d}"]
        assert stored.dtype == np.float16
        assert np.array_equal(stored, rec["cmap"].astype(np.float16))


def test_run_global_artifacts_match_the_scoring_seam():
    with tempfile.TemporaryDirectory() as d:
        root, manifest, banks, run_dir = run_once(d, "global", GLOBAL_CFG)
        assert_artifacts_match_seam(run_dir, banks, root, manifest, GLOBAL_CFG)


def test_every_run_saves_the_good_vs_scrap_distribution_figure():
    # one PNG per run dir, built from the already-scored records (no extra
    # forwards): the good-vs-scrap panel the notebooks plot by hand, with the
    # operating threshold drawn by plots.score_distributions itself
    with tempfile.TemporaryDirectory() as d:
        root, manifest, banks, run_dir = run_once(d, "global", GLOBAL_CFG)
        png = run_dir / "score_distributions.png"
        assert png.exists()
        assert png.stat().st_size > 0
