#!/usr/bin/env python3
"""Native-resolution tiling for PatchCore scoring (experiment config c4).

Each tile sits inside the backbone's pretraining distribution, defects keep
native pixel density and per-pass compute is bounded (study §3.3 Lever 3).
The anomaly canvas is stitched from per-tile maps (max); the image score is
the mean of the top-k tile scores. Tiles are filtered by the measured piece
bbox (+ pad) since fixed-fixture framing leaves empty background tiles.

Latency rule (unified with the global configs): only model forward + k-NN
scoring + canvas aggregation are timed — PNG decode, rotation warp, crop and
tile-tensor prep are excluded. First scored image is warmup (NaN latency),
same as the global-config branch.

Import-safe: no module-level side effects.
"""
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from scipy import ndimage

from framing import load_aligned
from patchcore import DEVICE, MEAN, STD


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


@torch.no_grad()
def score_image_tiled(extractor, bank, path, cfg, crop=None, row=None,
                      tile_topk=3, pad_px=100, score_sigma=4.0, device=None,
                      rotation=False):
    """Score one image at native resolution. Returns (image_score, anomaly
    canvas at native resolution, latency_ms over model forward + scoring).
    `rotation=True` warps the frame to the canonical bolt-hole orientation
    first (requires `row`, the manifest row carrying rot_deg/bbox)."""
    device = device or DEVICE
    img = load_gray(path, crop, align_row=row if (rotation and row is not None) else None)
    H, W = img.shape
    ts, stride = cfg["tile_size"], cfg["tile_stride"]
    ys, xs = tile_positions(H, W, ts, stride)
    ox, oy = (int(row.crop_x), int(row.crop_y)) if (row is not None and crop is not None) else (0, 0)
    canvas = np.zeros((H, W), dtype=np.float32)
    tiles = [(ty, tx, img[ty:ty + ts, tx:tx + ts]) for ty in ys for tx in xs
             if row is None or tile_keeps(row, ty, tx, ts, ox, oy, pad_px=pad_px)]
    if not tiles:
        tiles = [(ty, tx, img[ty:ty + ts, tx:tx + ts]) for ty in ys for tx in xs]
    tile_scores = []
    latency_s = 0.0
    for i in range(0, len(tiles), 8):
        batch = torch.cat([make_tile_tensor(t[2]) for t in tiles[i:i + 8]]).to(device)
        t0 = time.perf_counter()
        f = extractor(batch)
        for j in range(f.shape[0]):
            m = bank.score_image(f[j])
            m = F.interpolate(torch.from_numpy(m)[None, None], size=(ts, ts),
                              mode="bilinear", align_corners=False)[0, 0].numpy()
            m = ndimage.gaussian_filter(m, score_sigma)
            ty, tx, _ = tiles[i + j]
            canvas[ty:ty + ts, tx:tx + ts] = np.maximum(canvas[ty:ty + ts, tx:tx + ts], m)
            tile_scores.append(float(m.max()))
        latency_s += time.perf_counter() - t0
    top = sorted(tile_scores, reverse=True)[:tile_topk]
    return float(np.mean(top)), canvas, latency_s * 1000.0
