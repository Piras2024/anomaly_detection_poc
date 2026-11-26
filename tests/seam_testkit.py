#!/usr/bin/env python3
"""Shared fixtures for the scoring-seam test suites: the fake block-mean
extractor and the two-band gray-PNG writer used by both the seam tests and
the runner-artifact tests. Test stand-ins only — no assertions here."""
import numpy as np
import torch
from PIL import Image


class BlockMeanExtractor:
    """Extractor stand-in whose features depend on the input: the feature at
    each grid cell is the mean of channel 0 (normalized gray) over that
    cell's block, so uniform-content regions give exactly predictable feature
    values (and tile scores). Carries the module interface run() builds and
    uses (.backbone/.layers, .to(device).eval(), called on a batch);
    stateless, so two instances behave identically and a test can re-score
    through the seam."""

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
        return blocks.unsqueeze(1).to(x.device)


def write_lr_png(path, left=0, right=255, size=16):
    """A size x size gray PNG: left half `left`, right half `right`."""
    arr = np.empty((size, size), dtype=np.uint8)
    arr[:, :size // 2] = left
    arr[:, size // 2:] = right
    Image.fromarray(arr, mode="L").save(path)
