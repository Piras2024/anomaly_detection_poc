#!/usr/bin/env python3
"""Scoring seam for the PatchCore POC: score manifest rows, get records with maps.

One public function: `score_rows(rows, root, extractor, bank, cfg, poc) ->
records`. `rows` is one bucket's manifest rows (pandas DataFrame, prep already
decided); `cfg` is the design entry as it exists (tiling flag, tile_size/
tile_stride or input_size, rotation, crop); `poc` supplies tile top-k, tile
pad, score sigma and the global score pooling (score_pool/score_topk/
score_toppct/patch_num_neighbors; duck-typed: only those fields are read). It
returns one record per row — plain dicts with keys exactly
{"row", "score", "cmap", "latency_ms"}: the manifest row, the image score
(float), the full anomaly map and the latency in ms. The map is ALWAYS
present — global: the smoothed map at (input_size, input_size); tiled: the
native-resolution canvas at the loaded image's (H, W) — and the caller
decides keep or discard. The image score is pool_score of the smoothed map
in the global path (max by default) and the mean of the top-k tile scores
in the tiled path (cmap.max() coincides with it only for the global map,
or tile_topk=1); scores.csv stores whatever score the seam put in the
record.

Latency scope + warmup rule (the one authoritative statement; supersedes the
scattered copies that lived in runner.py, tiling.py and the tiled per-image
docstring): latency measures model forward + k-NN scoring + map aggregation
only — PNG decode, rotation warp, crop, resize and tensor prep are excluded
(the prep-time rule exemption). Batched forward and batched k-NN + GPU
upsampling are attributed evenly across their images (time / batch size,
plus each image's own smoothing time); the loader's batch is size- and
layer-scaled (patchcore.forward_batch_size: up to 24 @ input_size 1024 for
the layer2-first designs, the known-good 8/3 for the stride-4 L123 designs at
1024/1696), so cross-config latency comparisons confound batch size; the
prep pipeline itself runs in the loader's worker processes
(patchcore.LOADER_WORKERS), outside the measured window. The FIRST scored
image of every `score_rows` call
(one bucket = one call) is warmup and carries NaN latency, in both modes.

Dispatch on cfg["tiling"]: the global path (dataset -> loader -> batched
forward -> batched k-NN -> batched upsample -> smooth -> max) and the tiled
path (tiles -> batches -> forward -> k-NN -> upsample -> smooth -> canvas
max -> top-k) are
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
from tqdm.auto import tqdm

from framing import crop_of
from patchcore import DEVICE, poc_image_loader
from preprocessing import load_frame
from tiling import make_tile_tensor, tile_keeps, tile_positions


@torch.inference_mode()
def score_rows(rows, root, extractor, bank, cfg, poc):
    """Score one bucket of manifest rows against a memory bank.

    Returns a list of records, one per row, in row order: dicts with keys
    exactly {"row", "score", "cmap", "latency_ms"} — the manifest row, the
    image score (float: pool_score of the smoothed map in the global path
    (max by default), the mean of the top-k tile scores in the tiled path —
    the same as cmap.max() only for the global map, or tile_topk=1), the
    full anomaly map (always
    present; global at (input_size, input_size), tiled at the loaded image's
    native (H, W)) and the latency in ms under the module's latency scope +
    warmup rule (see the module docstring). Global and tiled modes dispatch
    on cfg["tiling"] and share this one interface.
    """
    if cfg["tiling"]:
        recs = _score_rows_tiled(rows, root, extractor, bank, cfg, poc)
    else:
        recs = _score_rows_global(rows, root, extractor, bank, cfg, poc)
    # Warmup rule, applied in one place: the first scored image of every
    # score_rows call is warmup; the private paths only measure.
    if recs:
        recs[0]["latency_ms"] = np.nan
    return recs


def _score_patch(bank, f_j, out_size, sigma, forward_share_s, num_neighbors=1):
    """One patch's scoring block, tiled path only (the global path batches
    k-NN + upsampling across the loader batch through bank.score_batch):
    k-NN distance to the bank -> bilinear upsample to (out_size, out_size)
    -> gaussian smoothing. Returns (smoothed map, latency seconds attributed
    to the patch: the batch's forward share plus the patch's own k-NN +
    upsample + smoothing — the latency-attribution shape of the module rule)."""
    t1 = time.perf_counter()
    m = bank.score_image(f_j, num_neighbors=num_neighbors)
    m = F.interpolate(torch.from_numpy(m)[None, None], size=(out_size, out_size),
                      mode="bilinear", align_corners=False)[0, 0].numpy()
    m = ndimage.gaussian_filter(m, sigma)
    return m, forward_share_s + time.perf_counter() - t1


REWEIGHT_NEIGHBORS = 9  # anomalib §2.3 num_neighbors, fixed — not a config knob


def pool_score(m, poc, f_j=None, bank=None):
    """Image score from the global anomaly map. max is the single hottest
    pixel (classic, noise-sensitive); topk averages the k hottest pixels and
    toppct the hottest ceil(score_toppct * map size) pixels (AnomalyDINO
    mean_top1p semantics) — both survive one noisy patch dominating the image
    while a real defect, spanning many patches, keeps scoring. reweight
    reproduces anomalib's contextual reweighting (§2.3) through the bank's
    two-step search (reweight_support): the hottest patch's backbone
    embedding finds its NN bank entry and that entry's REWEIGHT_NEIGHBORS
    support samples, and weight = (1 − softmax(distances from the embedding
    to those support rows, ascending))[0] scales the hot patch distance (the
    map max) — a hot patch whose neighborhood the bank covers densely keeps
    a uniform softmax (weight ≈ 1 − 1/9), an isolated one passes through at
    full distance. reweight needs the raw feature map f_j (D, h, w) and the
    bank, which the global path supplies; without them, like for unknown
    pools, the score falls back to max."""
    if poc.score_pool == "topk":
        return _topk_mean(m, max(1, min(int(poc.score_topk), m.size)))
    if poc.score_pool == "toppct":
        return _topk_mean(m, max(1, min(int(np.ceil(poc.score_toppct * m.size)),
                                        m.size)))
    if poc.score_pool == "reweight" and f_j is not None and bank is not None:
        return _reweight_score(m, f_j, bank)
    return float(m.max())


def _topk_mean(m, k):
    """Mean of the k largest values of a flattened map (k already clamped
    into [1, m.size] by the caller)."""
    return float(np.partition(m, -k, axis=None)[-k:].mean())


def _grid_cell(pos, out_size, grid_size):
    """Feature-grid cell of an upsampled-map coordinate: the inverse of
    bilinear align_corners=False ((pos + 0.5) * grid/out − 0.5) rounded to
    the nearest source node, clamped into the grid."""
    src = (pos + 0.5) * grid_size / out_size - 0.5
    return min(grid_size - 1, max(0, int(np.floor(src + 0.5))))


def _reweight_score(m, f_j, bank):
    """anomalib §2.3 contextual reweighting of the map-max score, the spec's
    two-step recipe: the hottest patch (smoothed-map argmax, mapped back to
    its feature-grid cell) supplies the backbone embedding; the bank's
    reweight_support finds that embedding's NN bank entry and the ascending
    distances from the embedding to the entry's REWEIGHT_NEIGHBORS support
    samples; weight = (1 − softmax(distances))[0] and the image score is
    weight × hot patch distance (the map max)."""
    D, h, w = f_j.shape
    ys, xs = np.unravel_index(int(np.argmax(m)), m.shape)
    emb = f_j[:, _grid_cell(ys, m.shape[0], h),
              _grid_cell(xs, m.shape[1], w)].reshape(1, D)
    _, d = bank.reweight_support(emb, REWEIGHT_NEIGHBORS)
    weight = float((1.0 - torch.softmax(d, dim=0))[0])
    return weight * float(m.max())


def _score_rows_global(rows, root, extractor, bank, cfg, poc):
    """Global path: dataset -> loader -> batched forward -> one batched k-NN
    pass for the whole batch (bank.score_batch) -> batched GPU upsampling ->
    one host transfer per batch -> per-image gaussian smoothing -> pool.
    The loader prepares the rows under the bank's own recipe prep variant
    (bank.meta, "none" when absent), so a bank can never be scored with
    mismatched prep. Batched forward and batched k-NN/upsampling are
    attributed evenly across their images (time / batch size); each image
    adds its own smoothing time. This path only measures: the warmup NaN on
    the first record is applied once in score_rows."""
    S = cfg["input_size"]
    loader = poc_image_loader(rows, S, root, rotation=bool(cfg["rotation"]),
                              prep_variant=bank.meta.get("prep_variant", "none"),
                              layers=tuple(cfg["layers"]))
    out = []
    for x, idx in tqdm(loader, desc="score", unit="img", leave=False):
        t0 = time.perf_counter()
        f = extractor(x.to(DEVICE))
        forward_s = time.perf_counter() - t0
        t1 = time.perf_counter()
        up = F.interpolate(bank.score_batch(f, num_neighbors=getattr(poc, "patch_num_neighbors", 1)),
                           size=(S, S), mode="bilinear",
                           align_corners=False)
        maps = up[:, 0].contiguous().cpu().numpy()
        knn_s = time.perf_counter() - t1
        for j in range(f.shape[0]):
            t2 = time.perf_counter()
            m = ndimage.gaussian_filter(maps[j], poc.score_sigma)
            smooth_s = time.perf_counter() - t2
            r = rows.iloc[int(idx[j])]
            out.append({"row": r, "score": pool_score(m, poc, f_j=f[j], bank=bank),
                        "cmap": m,
                        "latency_ms": (forward_s / f.shape[0]
                                       + knn_s / f.shape[0] + smooth_s) * 1000.0})
        # batch n's GPU tensors are dead once the per-image loop ends: drop them
        # before batch n+1's forward — the design's batch caps sit at the VRAM
        # ceiling with nothing else resident (f alone is ~3.8 GiB at 36 @ 768
        # L12), so the previous batch must not survive into the next forward
        del f, up, maps, x
    return out


def _score_rows_tiled(rows, root, extractor, bank, cfg, poc):
    """Tiled path: per image, tiles -> batches -> forward -> k-NN -> upsample
    -> smooth -> canvas max -> top-k. The frame loads through the prep seam
    under the bank's own recipe prep variant (bank.meta, "none" when absent),
    so a bank can never be scored with mismatched prep — the prep-consistency
    contract, shared with the global path; variant x tiled scoring QUALITY is
    unexercised by the grid (its arms are global designs). This path only
    measures: the warmup NaN on the first record is applied once in
    score_rows."""
    root = Path(root)
    prep_variant = bank.meta.get("prep_variant", "none")
    out = []
    for _, row in tqdm(rows.iterrows(), total=len(rows), desc="score", unit="img",
                       leave=False):
        score, canvas, lat_ms = _score_image_tiled(
            extractor, bank, root / row.rel_path, row, cfg,
            tile_topk=poc.tile_topk, pad_px=poc.tile_pad_px,
            score_sigma=poc.score_sigma, patch_num_neighbors=getattr(poc, "patch_num_neighbors", 1),
            rotation=bool(cfg["rotation"]), crop=bool(cfg["crop"]),
            prep_variant=prep_variant)
        out.append({"row": row, "score": score, "latency_ms": lat_ms,
                    "cmap": canvas})
    return out


@torch.no_grad()
def _score_image_tiled(extractor, bank, path, row, cfg, *, tile_topk, pad_px,
                       score_sigma, patch_num_neighbors=1, rotation=False, crop=True,
                       prep_variant="none"):
    """Score one image at native resolution (internal detail of the tiled
    path; the seam is score_rows). Returns (image_score, anomaly canvas at
    native resolution, latency_ms over forward + k-NN + map aggregation).
    The frame loads through the prep seam, load_frame(path, row, ...) with
    the design's rotation/crop flags passed straight through and the bank's
    recipe prep_variant applied; `row` is the manifest row carrying the
    framing columns the flags read."""
    img = load_frame(path, row, rotation=rotation, crop=crop,
                     prep_variant=prep_variant)
    H, W = img.shape
    ts, stride = cfg["tile_size"], cfg["tile_stride"]
    ys, xs = tile_positions(H, W, ts, stride)
    rect = crop_of(row) if crop else None
    ox, oy = (int(row.crop_x), int(row.crop_y)) if rect is not None else (0, 0)
    canvas = np.zeros((H, W), dtype=np.float32)
    tiles = [(ty, tx, img[ty:ty + ts, tx:tx + ts]) for ty in ys for tx in xs
             if rect is None or tile_keeps(row, ty, tx, ts, ox, oy, pad_px=pad_px)]
    if not tiles:
        tiles = [(ty, tx, img[ty:ty + ts, tx:tx + ts]) for ty in ys for tx in xs]
    tile_scores = []
    latency_s = 0.0
    for i in range(0, len(tiles), 8):
        batch = torch.cat([make_tile_tensor(t[2]) for t in tiles[i:i + 8]]).to(DEVICE)
        t0 = time.perf_counter()
        f = extractor(batch)
        forward_s = time.perf_counter() - t0
        for j in range(f.shape[0]):
            m, lat_s = _score_patch(bank, f[j], ts, score_sigma,
                                    forward_s / f.shape[0],
                                    num_neighbors=patch_num_neighbors)
            ty, tx, _ = tiles[i + j]
            canvas[ty:ty + ts, tx:tx + ts] = np.maximum(canvas[ty:ty + ts, tx:tx + ts], m)
            tile_scores.append(float(m.max()))
            latency_s += lat_s
    top = sorted(tile_scores, reverse=True)[:tile_topk]
    return float(np.mean(top)), canvas, latency_s * 1000.0
