#!/usr/bin/env python3
"""Runner-artifact characterization tests: runner.run() end to end on CPU with
a fake extractor, tiny synthetic banks and tiny gray PNGs in temp dirs. The
run artifacts must match the scoring seam's own records: scores.csv columns
and score values equal through score_rows, maps.npz/maps_index.json content
(tiled runs store the canvas downsampled by 4, global runs the full
working-resolution map; float16; no keep_maps sampling below the sample size),
config.json keys unchanged, and the first scored image of every bucket warmup
(NaN latency). No GPU, no dataset tree, no internal-helper inspection."""
import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

import runner
from patchcore import load_bank
from scoring import score_rows

SCORE_COLUMNS = ["condition", "config", "bucket", "subset", "split", "defect",
                 "rel_path", "score", "latency_ms"]
CONFIG_KEYS = {"condition", "cfg_name", "config", "poc", "force_refit", "bank",
               "recipe", "pipeline_version", "rotation_register"}

GLOBAL_CFG = {"tiling": False, "input_size": 8, "layers": ["layer2"],
              "crop": False, "rotation": False}
TILED_CFG = {"tiling": True, "tile_size": 8, "tile_stride": 8,
             "layers": ["layer2"], "crop": False, "rotation": False}


class BlockMeanExtractor:
    """Extractor stand-in with the module interface run() builds and uses
    (.to(device).eval(), called on a batch): the feature at each grid cell is
    the mean of channel 0 (normalized gray) over that cell's block, so scores
    track the input content. Stateless: two instances behave identically, so
    the test can re-score through the seam."""

    def __init__(self, backbone=None, layers=None, cell=4):
        self.backbone = "fake_block_mean"
        self.layers = list(layers or ["layer2"])
        self.cell = cell

    def to(self, device):
        return self

    def eval(self):
        return self

    @torch.no_grad()
    def __call__(self, x):
        b, _, H, W = x.shape
        h, w = H // self.cell, W // self.cell
        blocks = (x[:, 0, :h * self.cell, :w * self.cell]
                  .reshape(b, h, self.cell, w, self.cell).mean(dim=(2, 4)))
        return blocks.unsqueeze(1)


def write_lr_png(path, left=0, right=255, size=16):
    """A size x size gray PNG: left half `left`, right half `right`."""
    arr = np.empty((size, size), dtype=np.uint8)
    arr[:, :size // 2] = left
    arr[:, size // 2:] = right
    Image.fromarray(arr, mode="L").save(path)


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
        "rel_path": [e["rel_path"] for e in entries],
        "crop_x": nan, "crop_y": nan, "crop_w": nan,
        "bbox_x": nan, "bbox_y": nan, "bbox_d": nan,
    })


def run_once(tmp, name, cfg):
    """One full runner.run() in a temp world: seven tiny gray PNGs and a
    manifest with 2 train-good, 2 val-good, 2 test-scrap and 1 gray row, the
    extractor swapped for the fake. Returns (root, manifest, banks, run_dir);
    run() takes the final run dir itself (run_design creates the stamped dirs)."""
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
    banks, run_dir = root / "banks", root / "run"
    old = runner.PatchFeatureExtractor
    runner.PatchFeatureExtractor = BlockMeanExtractor
    try:
        runner.run("forate", name, cfg, manifest, {}, root=root, run_dir=run_dir,
                   banks_dir=banks, poc=runner.PocConfig(backbone="fake_block_mean"),
                   keep_maps=10)
    finally:
        runner.PatchFeatureExtractor = old
    return root, manifest, banks, run_dir


def assert_artifacts_match_seam(run_dir, banks, root, manifest, cfg, tiled):
    with open(run_dir / "config.json") as f:
        cfg_json = json.load(f)
    assert set(cfg_json) == CONFIG_KEYS | ({"tile_overlap_px"} if tiled else set())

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

    with open(run_dir / "maps_index.json") as f:
        assert json.load(f) == [rec["row"].rel_path for rec in recs]
    npz = np.load(run_dir / "maps.npz")
    assert set(npz.files) == {f"map_{i:03d}" for i in range(len(recs))}
    for i, rec in enumerate(recs):
        expected = rec["cmap"][::4, ::4] if tiled else rec["cmap"]
        stored = npz[f"map_{i:03d}"]
        assert stored.dtype == np.float16
        assert np.array_equal(stored, expected.astype(np.float16))


def test_run_global_artifacts_match_the_scoring_seam():
    with tempfile.TemporaryDirectory() as d:
        root, manifest, banks, run_dir = run_once(d, "global", GLOBAL_CFG)
        assert_artifacts_match_seam(run_dir, banks, root, manifest, GLOBAL_CFG,
                                    tiled=False)


def test_run_tiled_artifacts_store_canvas_downsampled_by_4():
    with tempfile.TemporaryDirectory() as d:
        root, manifest, banks, run_dir = run_once(d, "tiled", TILED_CFG)
        assert_artifacts_match_seam(run_dir, banks, root, manifest, TILED_CFG,
                                    tiled=True)
