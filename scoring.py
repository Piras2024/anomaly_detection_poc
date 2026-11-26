#!/usr/bin/env python3
"""Scoring seam for the PatchCore POC: score manifest rows, get records with maps.

One public function: `score_rows(rows, root, extractor, bank, cfg, poc) ->
records`. `rows` is one bucket's manifest rows (pandas DataFrame, prep already
decided); `cfg` is the design entry as it exists (tiling flag, tile_size/
tile_stride or input_size, rotation, crop); `poc` supplies tile top-k, tile
pad and score sigma (duck-typed: only those three fields are read). It
returns one record per row — plain dicts with keys exactly
{"row", "score", "cmap", "latency_ms"}: the manifest row, the image score
(float), the full anomaly map and the latency in ms. The map is ALWAYS
present — global: the smoothed map at (input_size, input_size); tiled: the
native-resolution canvas at the loaded image's (H, W) — and the caller
decides keep or discard (scores.csv stores the max).

Latency scope + warmup rule (the one authoritative statement; supersedes the
scattered copies that lived in runner.py, tiling.py and the tiled per-image
docstring): latency measures model forward + k-NN scoring + map aggregation
only — PNG decode, rotation warp, crop, resize and tensor prep are excluded
(the prep-time rule exemption). A batched forward is attributed evenly across
its images (forward time / batch size, plus each image's own k-NN +
map-aggregation time). The FIRST scored image of every `score_rows` call
(one bucket = one call) is warmup and carries NaN latency, in both modes.

Dispatch on cfg["tiling"]: the global path (dataset -> loader -> batched
forward -> k-NN -> upsample -> smooth -> max) and the tiled path (tiles ->
batches -> forward -> k-NN -> upsample -> smooth -> canvas max -> top-k) are
internal details behind the seam; the tiled per-image function moved here
from tiling.py and is private.

Import-safe: no module-level side effects.
"""
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage
from torch.utils.data import DataLoader

from framing import crop_of
from patchcore import DEVICE, PocImageDataset
from tiling import load_gray, make_tile_tensor, tile_keeps, tile_positions


def score_rows(rows, root, extractor, bank, cfg, poc):
    """Score one bucket of manifest rows against a memory bank.

    Returns a list of records, one per row, in row order: dicts with keys
    exactly {"row", "score", "cmap", "latency_ms"} — the manifest row, the
    image score (float, the max of the returned map), the full anomaly map
    (always present; global at (input_size, input_size), tiled at the loaded
    image's native (H, W)) and the latency in ms under the module's latency
    scope + warmup rule (see the module docstring). Global and tiled modes
    dispatch on cfg["tiling"] and share this one interface.
    """
    if cfg["tiling"]:
        return _score_rows_tiled(rows, root, extractor, bank, cfg, poc)
    return _score_rows_global(rows, root, extractor, bank, cfg, poc)


def _score_rows_global(rows, root, extractor, bank, cfg, poc):
    """Global path: dataset -> loader -> batched forward -> k-NN -> upsample
    -> smooth -> max. Batched forwards are attributed evenly across their
    images; the first image of the call is warmup (NaN latency)."""
    S = cfg["input_size"]
    loader = DataLoader(PocImageDataset(rows, S, root, rotation=bool(cfg["rotation"])),
                        batch_size=8, num_workers=0, shuffle=False)
    out = []
    for x, idx in loader:
        t0 = time.perf_counter()
        f = extractor(x.to(DEVICE))
        forward_s = time.perf_counter() - t0
        for j in range(f.shape[0]):
            t1 = time.perf_counter()
            m = bank.score_image(f[j])
            amap = F.interpolate(torch.from_numpy(m)[None, None], size=(S, S),
                                 mode="bilinear", align_corners=False)[0, 0].numpy()
            amap = ndimage.gaussian_filter(amap, poc.score_sigma)
            lat_ms = (forward_s / f.shape[0] + time.perf_counter() - t1) * 1000.0
            r = rows.iloc[int(idx[j])]
            out.append({"row": r, "score": float(amap.max()), "cmap": amap,
                        "latency_ms": lat_ms})
    if out:
        out[0]["latency_ms"] = np.nan
    return out


def _score_rows_tiled(rows, root, extractor, bank, cfg, poc):
    """Tiled path: per image, tiles -> batches -> forward -> k-NN -> upsample
    -> smooth -> canvas max -> top-k. The first image of the call is warmup
    (NaN latency)."""
    root = Path(root)
    out = []
    for k_img, (_, row) in enumerate(rows.iterrows()):
        crop = crop_of(row) if cfg["crop"] else None
        score, canvas, lat_ms = _score_image_tiled(
            extractor, bank, root / row.rel_path, cfg, crop=crop,
            row=row if crop else None, tile_topk=poc.tile_topk,
            pad_px=poc.tile_pad_px, score_sigma=poc.score_sigma,
            rotation=bool(cfg["rotation"]))
        out.append({"row": row, "score": score,
                    "latency_ms": np.nan if k_img == 0 else lat_ms, "cmap": canvas})
    return out


@torch.no_grad()
def _score_image_tiled(extractor, bank, path, cfg, crop=None, row=None,
                       tile_topk=3, pad_px=100, score_sigma=4.0, device=None,
                       rotation=False):
    """Score one image at native resolution (internal detail of the tiled
    path; the seam is score_rows). Returns (image_score, anomaly canvas at
    native resolution, latency_ms over forward + k-NN + map aggregation).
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
        forward_s = time.perf_counter() - t0
        for j in range(f.shape[0]):
            t1 = time.perf_counter()
            m = bank.score_image(f[j])
            m = F.interpolate(torch.from_numpy(m)[None, None], size=(ts, ts),
                              mode="bilinear", align_corners=False)[0, 0].numpy()
            m = ndimage.gaussian_filter(m, score_sigma)
            ty, tx, _ = tiles[i + j]
            canvas[ty:ty + ts, tx:tx + ts] = np.maximum(canvas[ty:ty + ts, tx:tx + ts], m)
            tile_scores.append(float(m.max()))
            latency_s += forward_s / f.shape[0] + (time.perf_counter() - t1)
    top = sorted(tile_scores, reverse=True)[:tile_topk]
    return float(np.mean(top)), canvas, latency_s * 1000.0
