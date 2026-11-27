#!/usr/bin/env python3
"""Tiled-path prep tests: crop=True through the scoring seam, CPU only.

The tiled path loads each frame through the prep seam with the design's
flags passed straight through, so a registered crop rect must reach the
tiles and the piece bbox must be read in crop coordinates (the crop-origin
offsets). Independent oracle arithmetic on the two-band fixture: the crop
is the right band, every tile score is the one-patch-bank k-NN distance for
gray 255, and the canvas keeps only the tiles the bbox keeps. No GPU, no
dataset tree, no inspection of internal helpers."""
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import scoring

from patchcore import MEAN, STD, MemoryBank
from scoring import score_rows
from seam_testkit import BlockMeanExtractor, write_lr_png

CPU = torch.device("cpu")
# This suite's contract is CPU-only; the seam defaults to patchcore.DEVICE,
# which is cuda on GPU boxes — pin it so the CPU bank and the features agree.
scoring.DEVICE = CPU
TOL = 1e-4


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


D_RIGHT = abs(norm_gray(255.0) - norm_gray(128.0))


def one_patch_bank():
    bank = MemoryBank(device=CPU)
    bank.bank = torch.tensor([[norm_gray(128.0)]], dtype=torch.float32)
    bank.meta = {"fake": True}
    return bank


def tiled_cfg(tile_size, tile_stride):
    return {"tiling": True, "tile_size": tile_size, "tile_stride": tile_stride,
            "layers": ["layer2"], "crop": True, "rotation": False}


def cropped_row(**cols):
    """One row with the registered crop (8, 0, 8) — the right band of the
    16x16 two-band fixture — and unmeasured bbox unless overridden."""
    base = {"rel_path": "img_0.png", "crop_x": 8, "crop_y": 0, "crop_w": 8,
            "bbox_x": np.nan, "bbox_y": np.nan, "bbox_d": np.nan}
    base.update(cols)
    return pd.DataFrame([base])


def test_tiled_crop_flag_applies_the_registered_rect():
    # Crop (8, 0, 8) of the 16x16 two-band frame is the 8x8 right band
    # (uniform gray 255); tile 8 -> one tile, canvas at the crop's (H, W),
    # score = the one-patch-bank distance for gray 255. An uncropped frame
    # would give a (16, 16) canvas.
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        write_lr_png(root / "img_0.png")
        recs = score_rows(cropped_row(), root, BlockMeanExtractor(cell=8),
                          one_patch_bank(), tiled_cfg(8, 8),
                          FakePoc(tile_topk=1, score_sigma=0))
    rec = recs[0]
    assert rec["cmap"].shape == (8, 8)
    assert np.allclose(rec["cmap"], D_RIGHT, atol=TOL)
    assert abs(rec["score"] - D_RIGHT) < TOL


def test_tiled_tile_keep_reads_the_bbox_through_the_crop_origin():
    # Same crop; bbox (13, 0, 3) in full-frame coords -> (5, 0, 3) in crop
    # coords via the crop origin (ox, oy) = (8, 0). Tile 4, stride 4, pad 0:
    # only the top-right tile overlaps the translated bbox, so the canvas
    # carries D_RIGHT only there. Without the origin translation the keep set
    # empties and the keep-everything fallback fills the whole canvas.
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        write_lr_png(root / "img_0.png")
        rows = cropped_row(bbox_x=13.0, bbox_y=0.0, bbox_d=3.0)
        recs = score_rows(rows, root, BlockMeanExtractor(cell=4),
                          one_patch_bank(), tiled_cfg(4, 4),
                          FakePoc(tile_topk=1, tile_pad_px=0, score_sigma=0))
    rec = recs[0]
    expected = np.zeros((8, 8), dtype=np.float32)
    expected[0:4, 4:8] = D_RIGHT
    assert np.allclose(rec["cmap"], expected, atol=TOL)
    assert abs(rec["score"] - D_RIGHT) < TOL
