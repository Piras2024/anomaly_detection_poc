#!/usr/bin/env python3
"""Tile geometry and prep helpers for native-resolution PatchCore scoring.

Each tile sits inside the backbone's pretraining distribution, defects keep
native pixel density and per-pass compute is bounded (study §3.3 Lever 3).
Tiles are filtered by the measured piece bbox (+ pad) since fixed-fixture
framing leaves empty background tiles. The scoring itself (per-tile maps,
canvas stitching, top-k image score, latency rule) lives behind the scoring
seam: `scoring.score_rows`.

Import-safe: no module-level side effects.
"""
import numpy as np
import pandas as pd
import torch
from PIL import Image

from framing import load_aligned
from patchcore import MEAN, STD


def tile_positions(H, W, ts, stride):
    ys = list(range(0, max(H - ts, 0) + 1, stride))
    xs = list(range(0, max(W - ts, 0) + 1, stride))
    if ys[-1] != H - ts:
        ys.append(H - ts)
    if xs[-1] != W - ts:
        xs.append(W - ts)
    return ys, xs


def load_gray(path, crop=None, align_row=None, frame_w=2592, frame_h=1944):
    """Grayscale array; `align_row` (a manifest row with rot_deg/bbox columns)
    triggers the canonical-rotation warp before the crop (framing.load_aligned)."""
    if align_row is not None:
        img = load_aligned(path, align_row)
    else:
        img = Image.open(path).convert("L")
    if crop is not None:
        x, y, w = crop
        img = img.crop((int(x), int(y), min(frame_w, int(x) + int(w)), min(frame_h, int(y) + int(w))))
    return np.asarray(img)


def make_tile_tensor(tile, mean=None, std=None):
    a = torch.from_numpy(tile.astype(np.float32) / 255.0).unsqueeze(0).repeat(3, 1, 1)
    return ((a - (MEAN if mean is None else mean)) / (STD if std is None else std)).unsqueeze(0)


def tile_keeps(row, ty, tx, ts, ox=0, oy=0, pad_px=100):
    """False for tiles entirely outside the measured piece bbox (+pad)."""
    bx, by, d = row.bbox_x, row.bbox_y, row.bbox_d
    if pd.isna(bx) or pd.isna(by) or pd.isna(d):
        return True
    bx, by = bx - ox, by - oy
    return not (tx > bx + d + pad_px or tx + ts < bx - pad_px or
                ty > by + d + pad_px or ty + ts < by - pad_px)
