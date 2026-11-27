#!/usr/bin/env python3
"""Reweight-pool tests (spec Seam 2): score_rows against a small synthetic
MemoryBank on CPU — a hot patch whose embedding is well-covered by the bank
neighborhood scores strictly lower than the same patch distance un-reweighted
(weight < 1, anomalib §2.3 contextual reweighting: the 9 nearest bank rows of
the hot patch embedding go through weight = (1 − softmax(distances))[0]),
an isolated embedding passes through at full distance (weight ≈ 1), and the
returned map is identical across pools (pooling affects only the image score).

The geometry is exact, not the code's own pipeline: a fake palette extractor
puts a known embedding at a known grid cell (hot cell left, background right,
like the two-band PNGs of the seam prior art), so the bank can be built as a
shell of rows at exactly the hot patch's distance (uniform softmax → weight
exactly 8/9) or as one lone row plus far-away background rows (softmax[0] ≈ 0
→ weight ≈ 1). Tiny gray PNGs in a temp dir, no GPU, no dataset tree, no
inspection of internal chunking or softmax bookkeeping."""
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from patchcore import MEAN, STD, MemoryBank
import scoring
from scoring import score_rows
from seam_testkit import write_lr_png

CPU = torch.device("cpu")
TOL = 1e-4

DIM = 10
D_HOT = 0.5  # the hot patch embedding's distance to its nearest bank row(s)
E_HOT = np.zeros(DIM, dtype=np.float32)
E_BG = np.zeros(DIM, dtype=np.float32)
E_BG[-1] = 10.0  # the background embedding: 10 away from E_HOT and the shell


def shell_rows():
    """The 9 support samples: DIM-1 bank rows at exactly D_HOT from E_HOT
    (d * unit_i for i = 0..DIM-2), so the hot embedding's 9 nearest bank
    distances are all D_HOT — softmax over 9 equal values is uniform."""
    rows = np.zeros((DIM - 1, DIM), dtype=np.float32)
    for i in range(DIM - 1):
        rows[i, i] = D_HOT
    return rows


def covered_bank():
    """9 shell rows at exactly D_HOT from E_HOT + one row at E_BG: the hot
    patch's nearest bank rows are the uniform shell (weight = 1 − 1/9) while
    the background cell scores 0 against its own row (the hot cell keeps the
    map argmax)."""
    bank = MemoryBank(device=CPU)
    bank.bank = torch.tensor(np.concatenate([shell_rows(), E_BG[None]]),
                             dtype=torch.float32, device=CPU)
    bank.meta = {"fake": True}
    return bank


def isolated_bank():
    """One lone row at exactly D_HOT from E_HOT + nine rows at E_BG: the hot
    embedding's 9 nearest bank distances are [D_HOT, 10 x 8] — softmax[0] ≈ 0
    (exp(D_HOT) vs exp(10)), so the weight ≈ 1 and the score passes through."""
    rows = np.concatenate([np.zeros((1, DIM), dtype=np.float32),
                           np.tile(E_BG, (9, 1))])
    rows[0, 0] = D_HOT
    bank = MemoryBank(device=CPU)
    bank.bank = torch.tensor(rows, dtype=torch.float32, device=CPU)
    bank.meta = {"fake": True}
    return bank


def norm_gray(g):
    """Feature value the documented prep rule ((g/255 - MEAN)/STD, channel 0)
    yields for gray level g — the palette key the extractor looks up."""
    return (g / 255.0 - MEAN[0].item()) / STD[0].item()


class PaletteExtractor:
    """Extractor stand-in putting a known embedding at a known grid cell: each
    cell's feature is the palette embedding of the cell's mean normalized gray
    (nearest palette key, so fp drift in the block mean cannot flip it).
    Carries the module interface the seam uses (.backbone/.layers,
    .to(device).eval(), called on a batch); output (B, D, h, w) like the real
    extractor's raw feature map."""

    def __init__(self, palette, cell=4):
        self.backbone = "fake_palette"
        self.layers = ["layer2"]
        self.cell = cell
        self.keys = [round(k, 6) for k in palette]
        self.emb = [np.asarray(palette[k], dtype=np.float32) for k in palette]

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
        out = torch.empty(b, h, w, DIM)
        for i in range(b):
            for y in range(h):
                for cx in range(w):
                    v = blocks[i, y, cx].item()
                    e = self.emb[min(range(len(self.keys)),
                                     key=lambda k: abs(self.keys[k] - v))]
                    out[i, y, cx] = torch.from_numpy(e)
        return out.permute(0, 3, 1, 2).to(x.device)


def palette_extractor():
    """Left half (gray 0) -> E_HOT, right half (gray 255) -> E_BG, at the
    2x2 feature grid of an 8 px input with cell=4."""
    return PaletteExtractor({norm_gray(0): E_HOT, norm_gray(255): E_BG})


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


class FakePoc:
    """Duck-typed PocConfig: the seam reads only these fields (sigma 0 keeps
    the map exact, so the map max is the hot patch distance)."""

    def __init__(self, tile_topk=3, tile_pad_px=100, score_sigma=0.0,
                 score_pool="max"):
        self.tile_topk = tile_topk
        self.tile_pad_px = tile_pad_px
        self.score_sigma = score_sigma
        self.score_pool = score_pool


def score_one(bank, poc):
    """One hot-left/bg-right image scored through the seam. The scoring device
    is pinned to CPU for the call only (this suite's contract is CPU-only; the
    mini_pytest runner shares one process, so a module-level pin would leak
    into the suites that score on the default device)."""
    saved = scoring.DEVICE
    scoring.DEVICE = CPU
    try:
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            write_lr_png(root / "img_0.png", left=0, right=255, size=8)
            recs = score_rows(manifest_rows("img_0.png"), root,
                              palette_extractor(), bank, global_cfg(), poc)
    finally:
        scoring.DEVICE = saved
    assert len(recs) == 1
    rec = recs[0]
    assert set(rec) == {"row", "score", "cmap", "latency_ms"}
    assert rec["row"].rel_path == "img_0.png"
    assert isinstance(rec["score"], float)
    return rec


def test_well_covered_hot_patch_scores_strictly_lower_than_max():
    # The hot patch embedding sits D_HOT from a uniform 9-row shell: softmax
    # over 9 equal distances is uniform, weight = 1 - 1/9 = 8/9, image score
    # = 8/9 x hot patch distance — strictly below the unreweighted map max.
    bank = covered_bank()
    rec_max = score_one(bank, FakePoc(score_pool="max"))
    rec_rw = score_one(bank, FakePoc(score_pool="reweight"))
    assert abs(rec_max["score"] - D_HOT) < TOL
    assert rec_rw["score"] < rec_max["score"]
    assert abs(rec_rw["score"] - (8.0 / 9.0) * D_HOT) < TOL


def test_isolated_embedding_passes_through_at_full_distance():
    # The hot patch embedding has one bank row at D_HOT and the next 8 at
    # distance 10: softmax of the ascending distances [D_HOT, 10 x 8] gives
    # the nearest row a ≈ 0 share (exp(0.5) vs exp(10)), weight ≈ 1 and the
    # image score keeps the full hot patch distance.
    bank = isolated_bank()
    rec_max = score_one(bank, FakePoc(score_pool="max"))
    rec_rw = score_one(bank, FakePoc(score_pool="reweight"))
    assert abs(rec_max["score"] - D_HOT) < TOL
    assert abs(rec_rw["score"] - rec_max["score"]) < TOL
    assert abs(rec_rw["score"] - D_HOT) < TOL


def test_returned_map_identical_across_pools():
    # Pooling affects only the image score: the same image through the same
    # bank returns the very same map under max and reweight (bit-identical,
    # not allclose) while the scores come out different.
    bank = covered_bank()
    rec_max = score_one(bank, FakePoc(score_pool="max"))
    rec_rw = score_one(bank, FakePoc(score_pool="reweight"))
    assert np.array_equal(rec_rw["cmap"], rec_max["cmap"])
    assert rec_rw["score"] != rec_max["score"]
