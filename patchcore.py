#!/usr/bin/env python3
"""Self-contained PatchCore implementation on torch/torchvision (POC §4).

Same algorithm as the notebook it was extracted from (Roth et al., CVPR 2022):
frozen ImageNet backbone -> concat patch embeddings from the configured layers
(upsampled to a common grid) + 3x3 avg-pool neighborhood aggregation ->
bounded patch pool (RAM guard) -> greedy farthest-point coreset -> memory bank.
Test patches are scored by chunked exact k-NN distance to the bank.

Grayscale input is replicated to 3 ImageNet-normalized channels (data are
8-bit gray). Every frame is prepared by one call into
preprocessing.load_frame — decode, canonical rotation to the bolt-hole
orientation, registered crop, square resize (the prep-time rule's owner).
Every bank carries its bank recipe — the prep-time rule
its data was prepared under plus its fit parameters (backbone, layers, tiling,
rotation, geometry, crop, tile pad, framing pipeline version, coreset mode,
coreset size + epoch cap or ratio, pool seed, pool caps) — stored as the bank
meta alongside the post-fit counters; `load_bank(expected_recipe=...)`
completeness-checks the saved recipe and compares it field by field, so a bank
can never be scored with mismatched prep or fit knobs.

Import-safe: no module-level side effects (device query only). Call `set_seed`
once from the entry point.
"""
import os
import random
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import torch
import torch.nn.functional as F
import torchvision
from torch import nn
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm

from framing import FRAME_H, FRAME_W, PIPELINE_VERSION
from preprocessing import load_frame

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

POOL_MAX_GPU, POOL_MAX_CPU = 500_000, 100_000
CORESET_MODE, CORESET_SIZE, CORESET_EPOCHS = "fps", 4096, 5


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(max(1, os.cpu_count() or 1))


def default_pool_max(pool_max_gpu=POOL_MAX_GPU, pool_max_cpu=POOL_MAX_CPU, device=None):
    device = device or DEVICE
    return pool_max_gpu if device.type == "cuda" else pool_max_cpu


class PocImageDataset(Dataset):
    """Gray PNGs (optional registered crop, optional canonical-rotation warp)
    resized to a square input, 3-channel normalized. Returns (tensor,
    positional index)."""

    def __init__(self, rows, input_size, root, mean=None, std=None,
                 frame_w=FRAME_W, frame_h=FRAME_H, rotation=False):
        self.rows = list(rows.itertuples())
        self.size = input_size
        self.root = Path(root)
        self.mean = MEAN if mean is None else mean
        self.std = STD if std is None else std
        self.frame_w, self.frame_h = frame_w, frame_h
        self.rotation = rotation

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        arr = load_frame(self.root / r.rel_path, r, rotation=self.rotation, crop=True,
                         resize=self.size)
        t = torch.from_numpy(arr.astype(np.float32) / 255.0).unsqueeze(0).repeat(3, 1, 1)
        return (t - self.mean) / self.std, i


FORWARD_BATCH = 8
FORWARD_REF_SIZE = 1024  # FORWARD_BATCH is calibrated at this input size


def poc_image_loader(rows, input_size, root, rotation=False, batch_size=None):
    """DataLoader over PocImageDataset with the study's canonical batching:
    FORWARD_BATCH images per forward at FORWARD_REF_SIZE, scaled ~quadratically
    for other input sizes so activation memory stays bounded (8 @ 1024,
    3 @ 1696), in manifest order, no workers. The batch size is shared by the
    bank fit and the scoring seam because latency attribution divides the
    forward time by it."""
    if batch_size is None:
        batch_size = max(1, round(FORWARD_BATCH * (FORWARD_REF_SIZE / input_size) ** 2))
    return DataLoader(PocImageDataset(rows, input_size, root, rotation=rotation),
                      batch_size=batch_size, num_workers=0, shuffle=False)


class PatchFeatureExtractor(nn.Module):
    """Frozen timm-style torchvision backbone; concat of the requested layers
    upsampled to a common grid + 3x3 avg-pool aggregation (paper §3.1).
    layer2+layer3 -> stride 8, layer1+layer2 -> stride 4 (Lever 1)."""

    ORDER = ("layer1", "layer2", "layer3", "layer4")

    def __init__(self, backbone, layers):
        super().__init__()
        self.backbone = backbone
        m = getattr(torchvision.models, backbone)(weights="DEFAULT")
        self.stem = nn.Sequential(m.conv1, m.bn1, m.relu, m.maxpool)
        for name in self.ORDER:
            setattr(self, name, getattr(m, name))
        self.layers = list(layers)

    @torch.no_grad()
    def forward(self, x):
        h = self.stem(x)
        feats = []
        for name in self.ORDER:
            h = getattr(self, name)(h)
            if name in self.layers:
                feats.append(h)
        size = feats[0].shape[-2:]
        feats = [f if f.shape[-2:] == size else F.interpolate(f, size=size, mode="bilinear", align_corners=False)
                 for f in feats]
        cat = torch.cat(feats, 1)
        del feats, h  # free the per-layer maps before the pooled copy (~2 GB each at 1696)
        return F.avg_pool2d(cat, 3, stride=1, padding=1)


def chunked_cdist_min(a, b, chunk=4096):
    """Min euclidean distance of each row of a to all rows of b, chunked."""
    mins = []
    for i in range(0, b.shape[0], chunk):
        mins.append(torch.cdist(a, b[i:i + chunk], compute_mode="use_mm_for_euclid_dist").min(dim=1).values.clamp_min_(0))
    return torch.stack(mins).min(dim=0).values


def chunked_cdist_knn(a, b, k=1, chunk=4096):
    """K smallest euclidean distances of each row of a to all rows of b
    (ascending) plus the indices of those rows in b, chunked over b so the
    temporary stays chunk*D. The callers are the reweighting's two bank
    searches (MemoryBank.reweight_support) and the k-NN patch scoring
    (MemoryBank.score_image/score_batch with num_neighbors > 1): k=1 for the
    NN-entry index of the hot patch embedding, k=REWEIGHT_NEIGHBORS for that
    entry's support-row indices, k=num_neighbors for the mean patch distance.
    chunked_cdist_min stays the min-only scoring path."""
    k = max(1, min(int(k), b.shape[0]))
    best_d, best_i = None, None
    for i in range(0, b.shape[0], chunk):
        d = torch.cdist(a, b[i:i + chunk], compute_mode="use_mm_for_euclid_dist").clamp_min_(0)
        top = d.topk(k, dim=1, largest=False)
        gi = top.indices + i
        if best_d is None:
            best_d, best_i = top.values, gi
        else:
            cat_d = torch.cat([best_d, top.values], dim=1)
            cat_i = torch.cat([best_i, gi], dim=1)
            top = cat_d.topk(k, dim=1, largest=False)
            best_d, best_i = top.values, torch.gather(cat_i, 1, top.indices)
    return best_d, best_i


def pool_cap(feat_dim, pool_max, device=None, vram_fraction=0.45):
    """Effective pool size: deterministic GPU memory guard.

    Uses a fixed fraction of *total* device memory instead of free memory, so
    the same card + feat_dim + pool_max always yield the same pool and a bank
    key fully describes its content. Two caveats:
    - fit only with an otherwise idle GPU: the fixed budget is not given back
      if another process holds VRAM (banks are cached, so fits are rare);
    - a different GPU model may resolve a different cap (recorded post-fit as
      pool_patches in the bank meta)."""
    device = device or DEVICE
    if device.type != "cuda":
        return pool_max
    total_b = torch.cuda.get_device_properties(device).total_memory
    cap = int((total_b * vram_fraction) // (4 * max(1, feat_dim)))
    return max(4096, min(pool_max, cap))


def _sq_dist_to_point(pool, a2, p):
    """Squared euclidean distance of every pool row from point `p` (one GEMV)."""
    return a2 - 2.0 * (pool @ p) + (p * p).sum()


def _row_sq_norms(pool, chunk=16384):
    """Row-wise squared norms, chunked so the temporary is chunk*D bytes
    (one pool-sized copy at chunk rows) instead of a second full pool copy
    from `pool * pool` — the OOM at pool_max_gpu=1e6 x D=1536."""
    a2 = torch.empty(pool.shape[0], device=pool.device, dtype=pool.dtype)
    for i in range(0, pool.shape[0], chunk):
        c = pool[i:i + chunk]
        a2[i:i + chunk] = (c * c).sum(1)
    return a2


def greedy_coreset(pool, ratio=0.1):
    """Greedy farthest-point coreset (documented approximation of paper §3.2).

    Selection runs entirely on squared distances (sqrt is monotone: argmax and
    min-updates pick the same points) against one point at a time via GEMV,
    instead of chunked cdist — same result, far fewer kernel launches."""
    n_sel = max(1, int(pool.shape[0] * ratio))
    a2 = _row_sq_norms(pool)
    start = int(_sq_dist_to_point(pool, a2, pool.mean(0)).argmax())
    sel = [start]
    d2 = _sq_dist_to_point(pool, a2, pool[start])
    for _ in tqdm(range(n_sel - 1), desc="coreset", leave=False):
        j = int(d2.argmax())
        sel.append(j)
        d2 = torch.minimum(d2, _sq_dist_to_point(pool, a2, pool[j]))
    return pool[torch.tensor(sel)]


SEQ_CHUNK = 4096  # replace phase: patches per NN GEMM (chunk x coreset_size fp32 block)


class _SeqState:
    """The sequential coreset's mutable state once filled: bank, row norms,
    dense pairwise distance matrix and the cached closest pair (the matrix
    only changes on a replacement, so it is rescanned only then)."""

    def __init__(self, bank):
        self.bank, self.size = bank, bank.shape[0]
        self.dist = torch.cdist(bank, bank)
        self.dist.fill_diagonal_(float("inf"))
        self.a2 = _row_sq_norms(bank)
        self.pair = None

    def closest_pair(self):
        if self.pair is None:
            flat = int(self.dist.argmin())
            self.pair = (flat // self.size, float(self.dist.view(-1)[flat]))
        return self.pair

    def replace(self, i, p):
        self.bank[i] = p
        self.a2[i] = (p * p).sum()
        self.dist[i] = _sq_dist_to_point(self.bank, self.a2, p).clamp_min_(0).sqrt_()
        self.dist[:, i] = self.dist[i]
        self.dist[i, i] = float("inf")
        self.pair = None

    def replace_chunk(self, c):
        """Run the replacement rule over chunk `c` in order; returns the
        number of replacements. Between replacements the bank is fixed, so
        the chunk's NN distances come from one GEMM and the next replacing
        patch is found with one host sync. After a replacement only the
        replaced column is recomputed for the rest of the chunk: rows whose
        nearest neighbor was the evicted point recompute their row minimum,
        every other row takes min(old NN, distance to the new point)."""
        d = torch.cdist(c, self.bank, compute_mode="use_mm_for_euclid_dist").clamp_min_(0)
        nn, nn_idx = d.min(dim=1)
        pos, replaced = 0, 0
        while pos < c.shape[0]:
            i, d_min = self.closest_pair()
            hits = (nn[pos:] > d_min).nonzero()
            if hits.numel() == 0:
                break
            k = pos + int(hits[0])
            self.replace(i, c[k])
            replaced += 1
            pos = k + 1
            if pos == c.shape[0]:
                break
            col = torch.cdist(c[pos:], c[k].view(1, -1),
                              compute_mode="use_mm_for_euclid_dist").squeeze(1).clamp_min_(0)
            d[pos:, i] = col
            sub_nn, sub_idx = nn[pos:], nn_idx[pos:]
            lost = (sub_idx == i).nonzero().squeeze(1)
            better = col < sub_nn
            sub_nn = torch.where(better, col, sub_nn)
            sub_idx = torch.where(better, torch.full_like(sub_idx, i), sub_idx)
            if lost.numel():
                sub_nn[lost], sub_idx[lost] = d[pos:][lost].min(dim=1)
            nn[pos:], nn_idx[pos:] = sub_nn, sub_idx
        return replaced


def sequential_coreset(batches, recipe, device=None, chunk=SEQ_CHUNK):
    """Sequential coreset building (arXiv 2501.09579 §IV), the seam both fit
    paths feed: per-batch patch-feature tensors in, bank + finalized meta out —
    no loader, extractor, tile or dataset awareness. Fill phase appends patches
    in stream order until the bank reaches recipe["coreset_size"]; replace phase
    then swaps the lower-index member of the bank's closest pair whenever a
    patch is strictly farther (fp32, no epsilon) than that pair — bank content
    is a pure function of the stream and the recipe (no seeded RNG, no
    GPU-dependent pool cap). The dense fp32 pairwise matrix (|M|² — why
    coreset_size is an absolute cap) is built once at fill, the replaced row
    recomputed with one GEMV and rescanned; passes repeat until a
    zero-replacement epoch, capped at recipe["coreset_epochs"]. The replace
    phase evaluates `chunk` patches per GEMM (ticket 06): same decisions in
    the same order as one patch at a time, a host sync only per replacement;
    `chunk` is a speed/memory knob, not part of the recipe. Returns the
    recipe as given plus the post-fit counters (bank_patches, patches_seen,
    replacements, epochs_run — deliberately not the FPS pool-counter names)."""
    device = device or DEVICE
    size = max(1, int(recipe["coreset_size"]))
    chunk = max(1, int(chunk))
    bank, state, filled, seen, replacements, epochs = None, None, 0, 0, 0, 0
    n_epochs = max(1, int(recipe["coreset_epochs"]))
    # progress-bar total only: a list is summed up front; a lazy stream may
    # publish patches_per_epoch after its first batch; from epoch 2 on, the
    # first epoch's count is known either way
    total = sum(len(b) for b in batches) if isinstance(batches, (list, tuple)) else None
    for _ in range(n_epochs):
        epochs += 1
        replaced = 0
        bar = tqdm(total=total, desc=f"seq coreset {epochs}/{n_epochs}", unit="patch",
                   unit_scale=True, leave=False)
        for batch in batches:
            if bar.total is None and getattr(batches, "patches_per_epoch", None):
                bar.total = batches.patches_per_epoch
                bar.refresh()
            batch = batch.to(device=device, dtype=torch.float32)
            start = 0
            if filled < size:
                if bank is None:
                    bank = torch.empty(size, batch.shape[1], device=device)
                start = min(size - filled, batch.shape[0])
                bank[filled:filled + start] = batch[:start]
                filled += start
                seen += start
                bar.update(start)
                if filled == size:
                    state = _SeqState(bank)
            for s in range(start, batch.shape[0], chunk):
                c = batch[s:s + chunk]
                replaced += state.replace_chunk(c)
                seen += c.shape[0]
                bar.update(c.shape[0])
                bar.set_postfix(filled=min(filled, size), replaced=replaced, refresh=False)
            batch = c = None  # release before the stream produces the next batch
        bar.close()
        total = total or bar.n
        replacements += replaced
        if filled < size or replaced == 0:
            break
    if bank is None:
        bank = torch.empty(0, 0, device=device)
    meta = {**recipe, "bank_patches": int(min(filled, size)), "patches_seen": int(seen),
            "replacements": int(replacements), "epochs_run": int(epochs)}
    print("memory bank:", meta)
    return bank[:filled], meta


def finalize_pool(pool_feats, recipe, pool_budget, device=None):
    """Finalize a patch pool into a coreset bank: concatenate the per-sample
    pooled features, cap to the pool budget and greedy-coreset it (ratio from
    the recipe); returns the bank tensor and the finalized meta — the recipe
    stored as the bank meta plus the post-fit counters. Shared by both fit
    paths (global loader and tiled pool)."""
    device = device or DEVICE
    if device.type == "cuda" and pool_feats:
        torch.cuda.empty_cache()
    pool = torch.from_numpy(np.concatenate(pool_feats)[:pool_budget].astype(np.float32)).to(device)
    bank = greedy_coreset(pool, ratio=recipe["coreset_ratio"])
    meta = {**recipe, "pool_patches": int(pool.shape[0]), "bank_patches": int(bank.shape[0])}
    print("memory bank:", meta)
    return bank, meta


RECIPE_KEYS = frozenset({
    "backbone", "layers", "tiling", "rotation", "input_size", "tile_size", "tile_stride",
    "crop_mode", "crop_margin_px", "crop_side", "tile_pad_px", "pipeline_version",
    "coreset_mode", "coreset_size", "coreset_epochs",
    "coreset_ratio", "pool_seed", "pool_max_gpu", "pool_max_cpu", "vram_fraction",
})


def bank_recipe(backbone, layers, tiling, rotation, input_size=None, tile_size=None,
                tile_stride=None, crop_mode=None, crop_margin_px=None, crop_side=None,
                tile_pad_px=None, pipeline_version=None, coreset_mode=CORESET_MODE,
                coreset_size=CORESET_SIZE, coreset_epochs=CORESET_EPOCHS, coreset_ratio=0.1,
                pool_seed=0, pool_max_gpu=POOL_MAX_GPU, pool_max_cpu=POOL_MAX_CPU,
                vram_fraction=0.45):
    """Build the bank recipe: the complete identity of a memory bank.

    One flat dict holding the prep-time rule the training data was prepared
    under (backbone, layers, tiling, rotation, geometry — input size for
    global entries, tile size + stride for tiled ones — crop mode + crop
    margin + resolved crop side at fit time, tile pad for tiled entries,
    framing pipeline version) plus the fit parameters (coreset mode; absolute
    coreset size + epoch cap for sequential fits; coreset ratio, pool seed,
    GPU/CPU pool caps and VRAM fraction for the FPS pool path). Every value is
    explicit; keys that do not apply to the coreset mode are stored as null,
    never dropped, so one schema serves both modes and the completeness check
    keeps treating null as a legitimate value (sequential banks null the pool
    knobs, FPS banks null size + epochs — two banks with the same recipe stay
    interchangeable and a sequential bank can never be silently loaded where
    an FPS bank was expected). Only the framing pipeline version defaults,
    from framing.PIPELINE_VERSION. crop_side is None when the entry uses
    content-mode or no crop; tiled entries carry rotation=False (no
    rotation-registered scoring)."""
    fps = coreset_mode == "fps"
    return {
        "backbone": backbone,
        "layers": list(layers),
        "tiling": tiling,
        "rotation": rotation,
        "input_size": input_size,
        "tile_size": tile_size,
        "tile_stride": tile_stride,
        "crop_mode": crop_mode,
        "crop_margin_px": crop_margin_px,
        "crop_side": crop_side,
        "tile_pad_px": tile_pad_px,
        "pipeline_version": PIPELINE_VERSION if pipeline_version is None else pipeline_version,
        "coreset_mode": coreset_mode,
        "coreset_size": None if fps else coreset_size,
        "coreset_epochs": None if fps else coreset_epochs,
        "coreset_ratio": coreset_ratio if fps else None,
        "pool_seed": pool_seed if fps else None,
        "pool_max_gpu": pool_max_gpu if fps else None,
        "pool_max_cpu": pool_max_cpu if fps else None,
        "vram_fraction": vram_fraction if fps else None,
    }


class _FeatureStream:
    """Re-iterable patch-feature stream for the sequential builder: every
    iteration (one per builder epoch) runs loader -> extractor again and yields
    (B*h*w, D) batches one at a time, so host memory stays O(batch) instead of
    O(all patches). Deliberately no __len__ (the builder would iterate to sum
    it); `patches_per_epoch` becomes known after the first batch, for the
    progress bar only. Nothing from batch k survives into forward k+1: the
    extractor output is dropped before the yield and the yielded batch right
    after it, so on the GPU the previous batch never stacks on the next
    forward's peak (at input_size 1696 one batch is ~2.2 GB)."""

    def __init__(self, extractor, loader, device):
        self.extractor, self.loader, self.device = extractor, loader, device
        self.patches_per_epoch = None

    def __iter__(self):
        for x, _ in self.loader:
            with torch.no_grad():
                f = self.extractor(x.to(self.device))
            B, D, h, w = f.shape
            if self.patches_per_epoch is None:
                self.patches_per_epoch = len(self.loader.dataset) * h * w
            out = f.permute(0, 2, 3, 1).reshape(B * h * w, D)
            del f
            yield out
            del out


class MemoryBank:
    """Coreset-subsampled patch memory bank with k-NN image scoring and the
    two-step support search behind the reweighting pool."""

    def __init__(self, device=None):
        self.device = device or DEVICE
        self.bank = None
        self.meta = {}

    @torch.no_grad()
    def fit(self, extractor, loader, pool_max=POOL_MAX_CPU, *, recipe):
        """Fit the memory bank from `loader`, dispatched on the recipe's
        coreset mode.

        The bank recipe (bank_recipe output) is required and becomes the bank
        meta, adding only the post-fit derived counters. FPS keeps the pool +
        random per-image sampling + greedy farthest-point path (ratio, pool
        seed and pool caps from the recipe); sequential streams the extracted
        patch batches straight through the builder seam — no patch pool ever
        exists, so the pool seed and caps are skipped entirely and bank
        content is a deterministic function of the manifest-ordered data and
        the recipe. The builder replays the stream once per epoch, so each
        epoch re-runs loader -> extractor (_FeatureStream) instead of holding
        every patch in host memory; cuDNN is pinned deterministic for the fit
        so the passes agree bit for bit."""
        if recipe["coreset_mode"] == "sequential":
            # cuDNN may pick nondeterministic kernels; each epoch re-extracts,
            # so the passes must agree bit for bit for the bank to be a pure
            # function of data + recipe.
            flags = torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark
            torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
            try:
                stream = _FeatureStream(extractor, loader, self.device)
                self.bank, self.meta = sequential_coreset(stream, recipe, self.device)
            finally:
                torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = flags
            return self
        rng = np.random.default_rng(recipe["pool_seed"])
        feats, pool_eff = [], None
        for x, _ in tqdm(loader, desc="patch features", leave=False):
            f = extractor(x.to(self.device))
            B, D, h, w = f.shape
            f = f.permute(0, 2, 3, 1).reshape(B, h * w, D).cpu().numpy()
            if pool_eff is None:
                pool_eff = pool_cap(D, pool_max, self.device, recipe["vram_fraction"])
            k = max(1, min(h * w, pool_eff // max(1, len(loader.dataset))))
            for j in range(B):
                idx = rng.choice(h * w, size=min(k, h * w), replace=False)
                feats.append(f[j, idx])
        self.bank, self.meta = finalize_pool(feats, recipe, pool_eff, self.device)
        return self

    @torch.no_grad()
    def score_image(self, f, num_neighbors=1):
        """Patch anomaly map: euclidean distance of each patch embedding to the
        bank. num_neighbors=1 is the min-only classic (patchcore-inspection);
        k > 1 scores the mean distance to the k nearest bank rows (anomalib
        PatchCore's m=9 default) — a patch with one coincidental close NN is
        pulled toward its own neighborhood while a genuinely novel patch keeps
        scoring: the good-tail smoothing the min-only map lacks."""
        D, h, w = f.shape
        x = f.reshape(D, h * w).T
        k = max(1, min(int(num_neighbors), self.bank.shape[0]))
        if k == 1:
            return chunked_cdist_min(x, self.bank).reshape(h, w).cpu().numpy()
        knn_d, _ = chunked_cdist_knn(x, self.bank, k=k)
        return knn_d.mean(dim=1).reshape(h, w).cpu().numpy()

    @torch.no_grad()
    def score_batch(self, f, temp_budget=1 << 28, num_neighbors=1):
        """Batched k-NN scoring: (B, D, h, w) patch features -> raw distance
        maps (B, 1, h, w) as a GPU tensor — the caller keeps map aggregation
        on the GPU and does one host transfer per batch instead of one per
        image. One chunked GEMM pass for all B images' patches (per-row
        arithmetic identical to score_image; num_neighbors > 1 scores the mean
        distance to the k nearest bank rows, same smoothing as there); query
        rows are sliced so the rows x bank fp32 temporary stays under
        `temp_budget` elements (the full 8 x 128 x 128 batch at input 1024
        against a 4096 bank is 2.1 GB as one block)."""
        B, D, h, w = f.shape
        x = f.permute(0, 2, 3, 1).reshape(B * h * w, D)
        step = max(1, temp_budget // max(1, self.bank.shape[0]))
        k = max(1, min(int(num_neighbors), self.bank.shape[0]))
        d = torch.empty(B * h * w, device=x.device, dtype=x.dtype)
        for i in range(0, x.shape[0], step):
            if k == 1:
                d[i:i + step] = chunked_cdist_min(x[i:i + step], self.bank)
            else:
                knn_d, _ = chunked_cdist_knn(x[i:i + step], self.bank, k=k)
                d[i:i + step] = knn_d.mean(dim=1)
        return d.view(B, 1, h, w)

    @torch.no_grad()
    def reweight_support(self, flat_emb, k):
        """Two-step bank search behind anomalib §2.3 contextual reweighting
        (the spec recipe): step 1, the nearest bank ENTRY of `flat_emb` (a
        k=1 search); step 2, that entry's k support samples — the k bank
        rows nearest to the entry, the entry itself among them at distance
        0. Returns (the entry's bank-row index, the distances from
        `flat_emb` to the k support rows, ascending) — the distances are
        measured from the hot patch embedding, not from the entry."""
        _, nn_i = chunked_cdist_knn(flat_emb, self.bank, k=1)
        entry = int(nn_i[0, 0])
        _, sup_i = chunked_cdist_knn(self.bank[entry:entry + 1], self.bank, k=k)
        d, _ = chunked_cdist_knn(flat_emb, self.bank[sup_i[0]], k=k)
        return entry, d[0]


def save_bank(bank, path):
    torch.save({"bank": bank.bank.cpu(), "meta": bank.meta}, path)


def _same_value(got, want):
    """Equality tolerant to list/tuple drift (e.g. layers serialized vs passed)."""
    if isinstance(got, (list, tuple)) and isinstance(want, (list, tuple)):
        return list(got) == list(want)
    return got == want


def load_bank(path, device=None, expected_recipe=None):
    """Load a saved bank; with an expected bank recipe, fail loudly instead of
    silently scoring with mismatched prep or fit knobs. The saved meta is
    completeness-checked first (every bank-recipe key present; None is a
    legitimate value) naming the missing key(s), then compared recipe-vs-
    recipe field by field: on mismatch one error lists every differing field
    with got/expected values and instructs to refit."""
    device = device or DEVICE
    saved = torch.load(path, map_location=device)
    bank = MemoryBank(device)
    bank.bank = saved["bank"].to(device)
    bank.meta = saved.get("meta", {})
    if expected_recipe is not None:
        missing = sorted(RECIPE_KEYS - bank.meta.keys())
        if missing:
            raise ValueError(f"{path}: saved meta is not a complete bank recipe — missing "
                             f"{', '.join(missing)} — refit with force_refit=True or delete the bank file")
        diffs = [f"{k}: got {bank.meta[k]!r}, expected {expected_recipe[k]!r}"
                 for k in sorted(RECIPE_KEYS) if not _same_value(bank.meta[k], expected_recipe[k])]
        if diffs:
            raise ValueError(f"{path}: bank recipe mismatch — " + "; ".join(diffs)
                             + " — refit with force_refit=True or delete the bank file")
    print("loaded bank:", path, tuple(bank.bank.shape))
    return bank
