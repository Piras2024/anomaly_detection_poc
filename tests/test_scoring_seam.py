#!/usr/bin/env python3
"""Scoring-seam tests: CPU only, fake input-dependent extractor, tiny synthetic bank.

Black-box through the one scoring seam, score_rows(rows, root, extractor,
bank, cfg, poc) -> records: record shape per mode, the unified warmup rule
(NaN latency on the first record of EVERY call, both modes), global map
smoothing honoring sigma (a sigma=0 run as the oracle) and the tiled canvas
max-aggregation + top-k mean image score (non-overlapping and overlapping
tiles). No GPU, no dataset tree, no inspection of internal helpers."""
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from scipy import ndimage

from patchcore import MEAN, STD, MemoryBank
from scoring import score_rows

CPU = torch.device("cpu")
TOL = 1e-4


class BlockMeanExtractor:
    """Extractor stand-in whose features depend on the input: the feature at
    each grid cell is the mean of channel 0 (normalized gray) over that
    cell's block, so uniform-content regions give exactly predictable
    feature values (and tile scores)."""

    def __init__(self, cell):
        self.cell = cell
        self.layers = ["layer2", "layer3"]
        self.backbone = "fake_block_mean"

    def __call__(self, x):
        b, _, H, W = x.shape
        h, w = H // self.cell, W // self.cell
        blocks = (x[:, 0, :h * self.cell, :w * self.cell]
                  .reshape(b, h, self.cell, w, self.cell).mean(dim=(2, 4)))
        return blocks.unsqueeze(1)


class FakePoc:
    """Duck-typed PocConfig: the seam reads only these three fields."""

    def __init__(self, tile_topk=3, tile_pad_px=100, score_sigma=4.0):
        self.tile_topk = tile_topk
        self.tile_pad_px = tile_pad_px
        self.score_sigma = score_sigma


def norm_gray(g):
    """Feature value the documented prep rule ((g/255 - MEAN)/STD, channel 0)
    yields for gray level g."""
    return (g / 255.0 - MEAN[0].item()) / STD[0].item()


# k-NN distance to the one-patch bank below for the gray levels the fixtures
# use: left band 0, right band 255, and the 127.5 mean a tile straddling the
# gray edge sees (independent oracle arithmetic, not the code's pipeline).
D_LEFT = abs(norm_gray(0.0) - norm_gray(128.0))
D_RIGHT = abs(norm_gray(255.0) - norm_gray(128.0))
D_MIXED = abs(norm_gray(127.5) - norm_gray(128.0))


def one_patch_bank():
    bank = MemoryBank(device=CPU)
    bank.bank = torch.tensor([[norm_gray(128.0)]], dtype=torch.float32)
    bank.meta = {"fake": True}
    return bank


def write_lr_png(path, left=0, right=255, size=16):
    """A size x size gray PNG: left half `left`, right half `right`."""
    arr = np.empty((size, size), dtype=np.uint8)
    arr[:, :size // 2] = left
    arr[:, size // 2:] = right
    Image.fromarray(arr, mode="L").save(path)


def manifest_rows(*rel_paths):
    """Rows carrying exactly the columns the seam reads (prep decided: no
    crop, no measured bbox)."""
    n = len(rel_paths)
    nan = np.full(n, np.nan)
    return pd.DataFrame({"rel_path": list(rel_paths), "crop_x": nan, "crop_y": nan,
                         "crop_w": nan, "bbox_x": nan, "bbox_y": nan, "bbox_d": nan})


def global_cfg(input_size=8):
    return {"tiling": False, "input_size": input_size, "layers": ["layer2"],
            "crop": False, "rotation": False}


def tiled_cfg(tile_size=8, tile_stride=8):
    return {"tiling": True, "tile_size": tile_size, "tile_stride": tile_stride,
            "layers": ["layer2"], "crop": False, "rotation": False}


def test_global_records_exact_shape_score_and_rows():
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        write_lr_png(root / "img_0.png", left=0, right=0)      # uniform black
        write_lr_png(root / "img_1.png", left=255, right=255)  # uniform white
        recs = score_rows(manifest_rows("img_0.png", "img_1.png"), root,
                          BlockMeanExtractor(cell=4), one_patch_bank(),
                          global_cfg(), FakePoc(score_sigma=0))
    assert len(recs) == 2
    for rec, rel, expected in zip(recs, ["img_0.png", "img_1.png"], [D_LEFT, D_RIGHT]):
        assert set(rec) == {"row", "score", "cmap", "latency_ms"}
        assert rec["row"].rel_path == rel
        assert isinstance(rec["score"], float)
        assert rec["cmap"].shape == (8, 8)  # (input_size, input_size)
        assert rec["score"] == float(rec["cmap"].max())  # the CSV max
        assert abs(rec["score"] - expected) < TOL  # constant map == k-NN distance
    assert recs[0]["score"] != recs[1]["score"]  # features track the input


def test_global_warmup_nan_on_first_record_of_every_call():
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        for i in range(3):
            write_lr_png(root / f"img_{i}.png", left=10 * i, right=200 + i)
        rows = manifest_rows(*[f"img_{i}.png" for i in range(3)])
        extractor, bank, cfg, poc = (BlockMeanExtractor(cell=4), one_patch_bank(),
                                     global_cfg(), FakePoc())
        for _ in range(2):  # the rule is per score_rows call, not per bank
            recs = score_rows(rows, root, extractor, bank, cfg, poc)
            assert [r["row"].rel_path for r in recs] == [f"img_{i}.png" for i in range(3)]
            assert np.isnan(recs[0]["latency_ms"])
            for rec in recs[1:]:
                assert rec["latency_ms"] > 0


def test_global_map_smoothing_honors_sigma():
    sigma = 1.5
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        write_lr_png(root / "img_0.png")                     # step edge -> non-constant map
        write_lr_png(root / "img_1.png", left=40, right=90)
        rows = manifest_rows("img_0.png", "img_1.png")
        extractor, bank, cfg = BlockMeanExtractor(cell=4), one_patch_bank(), global_cfg()
        raw = score_rows(rows, root, extractor, bank, cfg, FakePoc(score_sigma=0))
        smooth = score_rows(rows, root, extractor, bank, cfg, FakePoc(score_sigma=sigma))
    for r_raw, r_smooth in zip(raw, smooth):
        assert r_smooth["cmap"].shape == r_raw["cmap"].shape == (8, 8)
        assert np.allclose(r_smooth["cmap"], ndimage.gaussian_filter(r_raw["cmap"], sigma),
                           rtol=1e-6, atol=1e-7)
        assert r_smooth["score"] == float(r_smooth["cmap"].max())
        assert not np.allclose(r_smooth["cmap"], r_raw["cmap"])  # sigma did something


def test_tiled_records_exact_shape_and_nonoverlapping_topk_canvas():
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        write_lr_png(root / "img_0.png")  # 16x16: left half gray 0, right half gray 255
        recs = score_rows(manifest_rows("img_0.png"), root, BlockMeanExtractor(cell=8),
                          one_patch_bank(), tiled_cfg(tile_size=8, tile_stride=8),
                          FakePoc(tile_topk=3, score_sigma=0))
    assert len(recs) == 1
    rec = recs[0]
    assert set(rec) == {"row", "score", "cmap", "latency_ms"}
    assert rec["row"].rel_path == "img_0.png"
    assert isinstance(rec["score"], float)
    assert rec["cmap"].shape == (16, 16)  # native resolution of the loaded image
    # Non-overlapping tiles: left tiles see gray 0, right tiles gray 255; the
    # canvas is each tile's constant map (max-aggregation is a no-op there).
    assert np.allclose(rec["cmap"][:, :8], D_LEFT, atol=TOL)
    assert np.allclose(rec["cmap"][:, 8:], D_RIGHT, atol=TOL)
    # Tile scores [d_L, d_R, d_L, d_R] -> top-3 mean = (2*d_L + d_R)/3; a plain
    # mean would be (d_L + d_R)/2, so this pins the top-k contract.
    assert abs(rec["score"] - (2 * D_LEFT + D_RIGHT) / 3) < TOL


def test_tiled_warmup_nan_on_first_record_of_every_call():
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        for i in range(3):
            write_lr_png(root / f"img_{i}.png", left=10 * i, right=200 + i)
        rows = manifest_rows(*[f"img_{i}.png" for i in range(3)])
        extractor, bank, cfg, poc = (BlockMeanExtractor(cell=8), one_patch_bank(),
                                     tiled_cfg(), FakePoc())
        for _ in range(2):
            recs = score_rows(rows, root, extractor, bank, cfg, poc)
            assert [r["row"].rel_path for r in recs] == [f"img_{i}.png" for i in range(3)]
            assert np.isnan(recs[0]["latency_ms"])
            for rec in recs[1:]:
                assert rec["latency_ms"] > 0


def test_tiled_overlapping_tiles_max_aggregation_and_topk():
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        write_lr_png(root / "img_0.png")  # left half gray 0, right half gray 255
        recs = score_rows(manifest_rows("img_0.png"), root, BlockMeanExtractor(cell=8),
                          one_patch_bank(), tiled_cfg(tile_size=8, tile_stride=4),
                          FakePoc(tile_topk=5, score_sigma=0))
    rec = recs[0]
    # Stride 4 over 16 px -> 9 tiles; the middle column of tiles straddles the
    # gray edge (mean 127.5 -> D_MIXED, strictly the smallest tile score).
    # Max-aggregation must keep D_LEFT on the left half (D_LEFT > D_MIXED) and
    # D_RIGHT on the right half (D_RIGHT > D_MIXED) wherever tiles overlap.
    assert np.allclose(rec["cmap"][:, :8], D_LEFT, atol=TOL)
    assert np.allclose(rec["cmap"][:, 8:], D_RIGHT, atol=TOL)
    # Sorted tile scores: 3x D_LEFT, 3x D_RIGHT, 3x D_MIXED -> top-5 mean.
    assert abs(rec["score"] - (3 * D_LEFT + 2 * D_RIGHT) / 5) < TOL
