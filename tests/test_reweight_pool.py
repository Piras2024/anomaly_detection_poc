#!/usr/bin/env python3
"""Reweight-pool tests (spec Seam 2): score_rows against a small synthetic
MemoryBank on CPU — a hot patch whose embedding is well-covered by the bank
neighborhood scores strictly lower than the same patch distance un-reweighted
(weight < 1, anomalib §2.3 contextual reweighting, the spec's TWO-STEP recipe:
the hot patch embedding finds its nearest bank ENTRY, that entry's 9 support
samples — the 9 bank rows nearest to the entry, the entry itself among them —
supply the distances FROM the hot embedding, weight = (1 − softmax(distances))[0]),
an isolated embedding passes through at full distance (weight ≈ 1), and the
returned map is identical across pools (pooling affects only the image score).

The geometry is exact, not the code's own pipeline: a fake palette extractor
puts a known embedding at a known grid cell (hot cell left, background right,
like the two-band PNGs of the seam prior art), so the bank can be built as a
shell of rows at exactly the hot patch's distance (uniform softmax → weight
exactly 8/9), as one lone row plus far-away background rows (softmax[0] ≈ 0
→ weight ≈ 1), or as a shell with petals where the NN entry's support set
differs from the hot embedding's own 9-NN set — the two readings of the
recipe disagree and the oracle encodes the two-step one. Tiny gray PNGs in a
temp dir, no GPU, no dataset tree, no inspection of internal chunking or
softmax bookkeeping."""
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
    """9 shell rows at exactly D_HOT from E_HOT + one row at E_BG: the NN bank
    entry of the hot embedding is a shell row and its 9 support samples are
    the shell itself, so the hot embedding's distances to the support rows
    are all D_HOT — softmax over 9 equal values is uniform (weight = 1 − 1/9)
    — while the background cell scores 0 against its own row (the hot cell
    keeps the map argmax)."""
    bank = MemoryBank(device=CPU)
    bank.bank = torch.tensor(np.concatenate([shell_rows(), E_BG[None]]),
                             dtype=torch.float32, device=CPU)
    bank.meta = {"fake": True}
    return bank


def isolated_bank():
    """One lone row at exactly D_HOT from E_HOT + nine rows at E_BG: the NN
    bank entry is the lone row and its 9 support samples are the lone row
    plus 8 background rows, so the hot embedding's ascending support
    distances are [D_HOT, 10 x 8] — softmax[0] ≈ 0 (exp(D_HOT) vs exp(10)),
    so the weight ≈ 1 and the score passes through."""
    rows = np.concatenate([np.zeros((1, DIM), dtype=np.float32),
                           np.tile(E_BG, (9, 1))])
    rows[0, 0] = D_HOT
    bank = MemoryBank(device=CPU)
    bank.bank = torch.tensor(rows, dtype=torch.float32, device=CPU)
    bank.meta = {"fake": True}
    return bank


D_A = 2.0    # petal bank: shell radius, the hot embedding's distance to every shell row
T_OFF = 2.8  # petal bank: each petal sits T_OFF from its own shell row (< D_A*sqrt(2))


def petal_bank():
    """A bank where the two readings of the reweighting recipe disagree: 9
    shell rows D_A*unit_i (i = 0..8), a petal T_i = shell_i + T_OFF*e_9 per
    shell row, plus one row at E_BG (the background cell scores 0 against
    its own row, the hot cell keeps the map argmax). The hot embedding's OWN
    9-NN set is the bare shell — distances [D_A x9], uniform softmax, weight
    exactly 8/9, what a one-step k=9 search of the embedding would see. The
    TWO-STEP reading instead takes a shell row as the NN entry and that
    entry's 9 support samples — the entry itself, its petal (T_OFF away) and
    7 of the 8 other shell rows (D_A*sqrt(2) away, all farther than T_OFF) —
    so the distances FROM the hot embedding are [D_A x8, sqrt(D_A^2+T_OFF^2)],
    softmax[0] < 1/9 and the weight is strictly above 8/9. Every shell row is
    a 9-way tie for NN entry and every shell row has the same support
    geometry, so the oracle does not depend on tie-breaking."""
    rows = np.zeros((19, DIM), dtype=np.float32)
    for i in range(9):
        rows[i, i] = D_A
        rows[9 + i, i] = D_A
        rows[9 + i, -1] = T_OFF
    rows[18] = E_BG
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
    # The hot patch embedding sits D_HOT from a uniform 9-row shell: its NN
    # bank entry's support samples are the shell itself, so the softmax over
    # the 9 equal support distances is uniform, weight = 1 - 1/9 = 8/9, image
    # score = 8/9 x hot patch distance — strictly below the unreweighted map
    # max. (The support set happens to coincide with the embedding's own
    # 9-NN set here, so this oracle holds under either reading.)
    bank = covered_bank()
    rec_max = score_one(bank, FakePoc(score_pool="max"))
    rec_rw = score_one(bank, FakePoc(score_pool="reweight"))
    assert abs(rec_max["score"] - D_HOT) < TOL
    assert rec_rw["score"] < rec_max["score"]
    assert abs(rec_rw["score"] - (8.0 / 9.0) * D_HOT) < TOL


def test_isolated_embedding_passes_through_at_full_distance():
    # The NN bank entry of the hot embedding (one row at D_HOT) has the next
    # 8 support samples at distance 10, so the ascending support distances
    # [D_HOT, 10 x 8] give the nearest row a ≈ 0 softmax share (exp(0.5) vs
    # exp(10)), weight ≈ 1 and the image score keeps the full hot patch
    # distance.
    bank = isolated_bank()
    rec_max = score_one(bank, FakePoc(score_pool="max"))
    rec_rw = score_one(bank, FakePoc(score_pool="reweight"))
    assert abs(rec_max["score"] - D_HOT) < TOL
    assert abs(rec_rw["score"] - rec_max["score"]) < TOL
    assert abs(rec_rw["score"] - D_HOT) < TOL


def test_two_step_support_set_differs_from_the_hot_embeddings_own_neighbors():
    # The spec's two-step recipe on a bank built so the two readings
    # disagree. Step 1: the hot embedding's NN bank ENTRY (a shell row).
    # Step 2: that entry's 9 support samples — the entry itself, its petal
    # (T_OFF away) and 7 of the 8 other shell rows (D_A*sqrt(2) away). Step
    # 3: the distances FROM the hot embedding are [D_A x8,
    # sqrt(D_A^2 + T_OFF^2)], so softmax[0] = 1/(8 + e^(sqrt(D_A^2+T_OFF^2)-D_A))
    # < 1/9 and the weight EXCEEDS the uniform 8/9 the one-step reading (the
    # hot embedding's own 9 NNs = the bare shell, distances [D_A x9]) would
    # give. Expected weight hand-worked from the geometry, not read back
    # from the code; the one-step implementation scores 8/9 x D_A and fails
    # this by ~0.06.
    bank = petal_bank()
    rec_max = score_one(bank, FakePoc(score_pool="max"))
    rec_rw = score_one(bank, FakePoc(score_pool="reweight"))
    d_pet = float(np.sqrt(D_A ** 2 + T_OFF ** 2))
    exp_weight = float(1.0 - torch.softmax(torch.tensor([D_A] * 8 + [d_pet]), dim=0)[0])
    assert abs(rec_max["score"] - D_A) < TOL
    assert abs(rec_rw["score"] - exp_weight * D_A) < TOL


def test_returned_map_identical_across_pools():
    # Pooling affects only the image score: the same image through the same
    # bank returns the very same map under max and reweight (bit-identical,
    # not allclose) while the scores come out different.
    bank = covered_bank()
    rec_max = score_one(bank, FakePoc(score_pool="max"))
    rec_rw = score_one(bank, FakePoc(score_pool="reweight"))
    assert np.array_equal(rec_rw["cmap"], rec_max["cmap"])
    assert rec_rw["score"] != rec_max["score"]
