#!/usr/bin/env python3
"""Self-contained PatchCore implementation on torch/torchvision (POC §4).

Same algorithm as the notebook it was extracted from (Roth et al., CVPR 2022):
frozen ImageNet backbone -> concat patch embeddings from the configured layers
(upsampled to a common grid) + 3x3 avg-pool neighborhood aggregation ->
sequential coreset subsampling to the configured size -> memory bank.
Test patches are scored by chunked exact k-NN distance to the bank.
With the recipe's stream_cache key the fit streams through an fp16 replay
cache (StreamCache): the backbone extracts once, the later builder epochs
replay the cached batches bit for bit, and the fp16 quantization is part of
the bank recipe (a cached and an uncached fit are different banks by
construction).
An augmented recipe streams the fit-time views through the same path: epoch 1
the clean prepared originals, epochs 2+ one fresh view per image per epoch
(preprocessing.augment_view, drawn from the recipe's aug_seed).

Grayscale input is expanded to 3 ImageNet-normalized channels through one
shared pure tail — 2-D gray replicates to three identical channels, a (3, H, W)
prep-variant stack passes through (data are 8-bit gray; the channels variant
supplies the stack). Every frame is prepared by one call into
preprocessing.load_frame — decode, canonical rotation to the bolt-hole
orientation, registered crop, prep variant, square resize (the prep-time
rule's owner).
Every bank carries its bank recipe — the prep-time rule
its data was prepared under plus its fit parameters (backbone, layers, tiling,
rotation, geometry, crop, tile pad, framing pipeline version, coreset size +
epoch cap, augmentation policy + seed, gray-zone split) — stored as the bank
meta alongside the post-fit counters;
`load_bank(expected_recipe=...)` completeness-checks the saved recipe and
compares it field by field, so a bank can never be scored with mismatched prep
or fit knobs.

Import-safe: no module-level side effects (device query only). Call `set_seed`
once from the entry point.
"""
import os
import queue
import random
import shutil
import threading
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
from preprocessing import augment_view, load_frame, view_seed

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

CORESET_SIZE, CORESET_EPOCHS = 4096, 5


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(max(1, os.cpu_count() or 1))


def expand_to_3(arr):
    """Expand a prepared frame to the (3, H, W) float tensor the ImageNet
    normalization consumes: 2-D gray replicates to three identical channels —
    bit-identical to the historical replication tail — and a (3, H, W)
    prep-variant stack passes through unreplicated. The one shared tail both
    normalization sites run (PocImageDataset and tiling.make_tile_tensor), so
    every consumer tolerates the seam's widened return contract."""
    t = torch.from_numpy(arr.astype(np.float32) / 255.0)
    return t.unsqueeze(0).repeat(3, 1, 1) if t.ndim == 2 else t


class PocImageDataset(Dataset):
    """Gray PNGs (optional registered crop, optional canonical-rotation warp)
    prepared under `prep_variant` (a registered preprocessing.PREP_VARIANTS
    name; the channels variant returns a (3, H, W) stack the shared
    expand-to-3 tail passes through), resized to a square input, 3-channel
    normalized. Returns (tensor, positional index).

    Fit-time views compose here, after the prep-time rule and before
    normalization, when a view policy is configured (the fit path only —
    MemoryBank.fit sets it from the bank recipe): epoch 1 streams the clean
    prepared originals and every later epoch one fresh augmented view per
    image, seeded per (image, epoch) from the policy's seed. The default
    configuration (policy "none") never augments — the scoring path's
    loaders are never configured for views."""

    def __init__(self, rows, input_size, root, mean=None, std=None,
                 frame_w=FRAME_W, frame_h=FRAME_H, rotation=False,
                 prep_variant="none"):
        self.rows = list(rows.itertuples())
        self.size = input_size
        self.root = Path(root)
        self.mean = MEAN if mean is None else mean
        self.std = STD if std is None else std
        self.frame_w, self.frame_h = frame_w, frame_h
        self.rotation = rotation
        self.prep_variant = prep_variant
        self.augmentation, self.aug_seed, self.epoch = "none", None, 1

    def __len__(self):
        return len(self.rows)

    def set_view(self, augmentation, aug_seed):
        """Configure the fit-time view policy and its seed — the fit path's
        only configuration route, so the stream is a pure function of the
        recipe — and restart at epoch 1 (the clean originals)."""
        self.augmentation, self.aug_seed = augmentation, aug_seed
        self.epoch = 1

    def set_epoch(self, epoch):
        """Builder-epoch boundary, announced by the feature stream at the
        start of each pass: epoch 1 streams clean originals, epochs 2+ views."""
        self.epoch = int(epoch)

    def __getitem__(self, i):
        r = self.rows[i]
        arr = load_frame(self.root / r.rel_path, r, rotation=self.rotation, crop=True,
                         resize=self.size, prep_variant=self.prep_variant)
        if self.augmentation != "none" and self.epoch > 1:
            arr = augment_view(arr, self.augmentation,
                               view_seed(self.aug_seed, i, self.epoch))
        t = expand_to_3(arr)
        return (t - self.mean) / self.std, i


# Forward-batch VRAM caps, calibrated on the study GPU (RTX 3080 Ti, 11.6 GiB)
# against the historical 8 @ 1024 envelope (probe peaks: backbone activations
# scale ~2.0e-8 batch*size^2 bytes for layer2-first designs, ~3.7e-8 when
# layer1 feeds the concat; the patch-feature tensor and its permute-rows copy
# coexist transiently at 2x its bytes; a cdist fp32 block costs ~1.06x its
# output; pass 1 of the fp16 stream cache holds the fp32 batch plus up to
# QUEUE_DEPTH+1 fp16 copies = 2.5x its bytes). Both caps are pure functions of
# the design, so the batch stays a pure function of the design and the bank
# never depends on machine state.
FORWARD_ACT_UNITS = 24 * 1024 * 1024  # activations: batch x size^2 px-units
FORWARD_FEATURE_BYTES = int(3.9 * 1024**3)  # patch-feature tensor per forward
_LAYER_STRIDE = {"layer1": 4, "layer2": 8, "layer3": 16, "layer4": 32}
_LAYER_WIDTHS = {"layer1": 256, "layer2": 512, "layer3": 1024, "layer4": 2048}


def forward_batch_size(input_size, layers=None):
    """Loader batch per forward: a pure function of the design entry (input
    size + layer tuple, no state), shared by the bank fit and the scoring seam
    because latency attribution divides the forward time by it.

    Two VRAM caps bound it (the knobs behind "use more VRAM to go faster"):
    FORWARD_ACT_UNITS bounds backbone activations (batch x size^2 — the
    historical 8 @ 1024 envelope raised to 24 @ 1024), and
    FORWARD_FEATURE_BYTES bounds the patch-feature tensor: batch x
    (size / stride)^2 x D x 4 bytes, where stride is the first concat layer's
    (features are upsampled to its grid) and D the concat width. The feature
    cap is what holds the stride-4 L123 designs (D=1792) at their known-good
    batch — 8 @ 1024 and 3 @ 1696, the 1696 corner already peaked ~7.7 GiB —
    while the layer2-first designs scale to whichever cap binds first: 24 and
    20 @ 1024 (L23 / L12), 36 @ 768, 9 @ 1696, 125 @ 448. With `layers`
    unknown, the worst study shape (stride 4, D 1792) is assumed.
    Widths/strides are the ResNet-50-family geometry every POC backbone
    shares."""
    size = int(input_size)
    act_cap = max(1, round(FORWARD_ACT_UNITS / size**2))
    stride, width = 4, 1792
    if layers:
        names = [str(l) for l in layers]
        stride = min(_LAYER_STRIDE.get(n, 4) for n in names)
        width = sum(_LAYER_WIDTHS.get(n, 2048) for n in names)
    grid = -(-size // stride)  # ceil: never underestimate the feature tensor
    feat_cap = max(1, int(FORWARD_FEATURE_BYTES // (grid * grid * width * 4)))
    return max(1, min(act_cap, feat_cap))


# prep worker processes (PNG decode, rotation warp, resize, normalization):
# the prep pipeline runs parallel to the GPU forward instead of serializing
# with it; POC_LOADER_WORKERS=0 restores the historical single-process loader
LOADER_WORKERS = max(0, int(os.environ.get("POC_LOADER_WORKERS", "8")))


def _worker_init(worker_id):
    # forked workers inherit the main process's full torch thread pool: one
    # thread each keeps the prep workers from thrashing the cores (the heavy
    # prep work is PIL/numpy, outside torch's pool anyway)
    torch.set_num_threads(1)


def poc_image_loader(rows, input_size, root, rotation=False, batch_size=None,
                     prep_variant="none", workers=None, layers=None):
    """DataLoader over PocImageDataset with the study's canonical batching:
    forward_batch_size(input_size, layers) images per forward — the design's
    VRAM caps (activations, patch-feature tensor), raised from the historical
    8 @ 1024 to up to 24 @ 1024 for the layer2-first designs while the
    stride-4 L123 designs keep their known-good batch — in manifest order, no
    shuffle. The
    batch size is shared by the bank fit and the scoring seam because latency
    attribution divides the forward time by it; the prep variant names the
    registered preprocessing.PREP_VARIANTS rule the frames are prepared under.

    `workers` prep worker processes run the prep pipeline parallel to the GPU
    forward (default LOADER_WORKERS, overridable via POC_LOADER_WORKERS;
    workers=0 is the historical single-process loader). Manifest order is
    preserved (shuffle=False, positional indices returned with each batch) and
    the fit-time views are worker-agnostic — seeded per (image, epoch), not
    per worker draw, and the builder announces the epoch before each loader
    iteration forks its workers. pin_memory is on when CUDA is, staging the
    batches through page-locked host memory for the copy to the GPU; each
    worker gets one torch thread (it otherwise inherits the main process's
    full pool)."""
    if batch_size is None:
        batch_size = forward_batch_size(input_size, layers)
    if workers is None:
        workers = LOADER_WORKERS
    workers = int(workers)
    return DataLoader(
        PocImageDataset(rows, input_size, root, rotation=rotation,
                        prep_variant=prep_variant),
        batch_size=batch_size, num_workers=workers, shuffle=False,
        pin_memory=torch.cuda.is_available(),
        worker_init_fn=_worker_init if workers > 0 else None)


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


def _sq_dist_to_point(pool, a2, p):
    """Squared euclidean distance of every pool row from point `p` (one GEMV)."""
    return a2 - 2.0 * (pool @ p) + (p * p).sum()


def _row_sq_norms(pool, chunk=16384):
    """Row-wise squared norms, chunked so the temporary is chunk*D bytes
    (one pool-sized copy at chunk rows) instead of a second full pool copy
    from `pool * pool` — the OOM at a 1e6-row pool x D=1536."""
    a2 = torch.empty(pool.shape[0], device=pool.device, dtype=pool.dtype)
    for i in range(0, pool.shape[0], chunk):
        c = pool[i:i + chunk]
        a2[i:i + chunk] = (c * c).sum(1)
    return a2


SEQ_CHUNK = 16384  # replace phase: patches per NN GEMM (chunk x coreset_size fp32 block)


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


def sequential_coreset(batches, recipe, device=None, chunk=SEQ_CHUNK, stream_cache_dir=None):
    """Sequential coreset building (arXiv 2501.09579 §IV), the fit path's
    builder seam: per-batch patch-feature tensors in, bank + finalized meta
    out — no loader, extractor, tile or dataset awareness. Fill phase appends
    patches in stream order until the bank reaches recipe["coreset_size"];
    replace phase then swaps the lower-index member of the bank's closest pair
    whenever a patch is strictly farther (fp32, no epsilon) than that pair —
    bank content is a pure function of the stream and the recipe (no seeded
    RNG). The dense fp32 pairwise matrix (|M|² — why
    coreset_size is an absolute cap) is built once at fill, the replaced row
    recomputed with one GEMV and rescanned; passes repeat until a
    zero-replacement epoch, capped at recipe["coreset_epochs"]. The replace
    phase evaluates `chunk` patches per GEMM (ticket 06): same decisions in
    the same order as one patch at a time, a host sync only per replacement;
    `chunk` is a speed/memory knob, not part of the recipe. With the recipe's
    stream_cache key the lazy stream wraps in an fp16 replay cache
    (StreamCache) so the source extracts once for all passes —
    `stream_cache_dir` is the data-disk directory the ephemeral cache file
    lives in, required when the cache is on. Returns the
    recipe as given plus the post-fit counters (bank_patches, patches_seen,
    replacements, epochs_run)."""
    device = device or DEVICE
    size = max(1, int(recipe["coreset_size"]))
    chunk = max(1, int(chunk))
    cache = None
    if recipe.get("stream_cache") == "fp16":
        if isinstance(batches, (list, tuple)):
            raise ValueError(
                "stream_cache 'fp16' over a materialized list stream cannot honor the "
                "fp16 recipe (a list is already in memory and carries no "
                "patches_per_epoch) — pass a lazy re-iterable stream or drop stream_cache")
        if stream_cache_dir is None:
            raise ValueError(
                "stream_cache 'fp16' needs stream_cache_dir (a data-disk directory for "
                "the ephemeral replay cache), got None")
        cache = StreamCache(batches, stream_cache_dir)
        batches = cache
    bank, state, filled, seen, replacements, epochs = None, None, 0, 0, 0, 0
    n_epochs = max(1, int(recipe["coreset_epochs"]))
    # progress-bar total only: a list is summed up front; a lazy stream may
    # publish patches_per_epoch after its first batch; from epoch 2 on, the
    # first epoch's count is known either way
    total = sum(len(b) for b in batches) if isinstance(batches, (list, tuple)) else None
    try:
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
    finally:
        if cache is not None:
            cache.close()
    if bank is None:
        bank = torch.empty(0, 0, device=device)
    meta = {**recipe, "bank_patches": int(min(filled, size)), "patches_seen": int(seen),
            "replacements": int(replacements), "epochs_run": int(epochs)}
    print("memory bank:", meta)
    return bank[:filled], meta


RECIPE_KEYS = frozenset({
    "backbone", "layers", "tiling", "rotation", "input_size", "tile_size", "tile_stride",
    "crop_mode", "crop_margin_px", "crop_side", "tile_pad_px", "pipeline_version",
    "coreset_size", "coreset_epochs", "stream_cache",
    "augmentation", "aug_seed", "gray_split", "prep_variant",
})

# The retired FPS-coreset keys (spec "FPS mode deleted outright"): a recipe or
# study configuration still asking for one fails loudly naming it — FPS mode
# was removed (sequential is the only fit path) and no silent fallback exists
# to masquerade as a result.
RETIRED_FPS_KEYS = frozenset({
    "coreset_mode", "coreset_ratio", "pool_seed", "pool_max_gpu", "pool_max_cpu",
    "vram_fraction",
})


def bank_recipe(backbone, layers, tiling, rotation, input_size=None, tile_size=None,
                tile_stride=None, crop_mode=None, crop_margin_px=None, crop_side=None,
                tile_pad_px=None, pipeline_version=None, coreset_size=CORESET_SIZE,
                coreset_epochs=CORESET_EPOCHS, stream_cache=None, augmentation="none",
                aug_seed=0, gray_split="none", prep_variant="none", **extra):
    """Build the bank recipe: the complete identity of a memory bank.

    One flat dict holding the prep-time rule the training data was prepared
    under (backbone, layers, tiling, rotation, geometry — input size for
    global entries, tile size + stride for tiled ones — crop mode + crop
    margin + resolved crop side at fit time, tile pad for tiled entries,
    framing pipeline version) plus the fit parameters (absolute coreset size
    + epoch cap of the sequential builder; the fp16 replay-cache policy
    (StreamCache) — None or "fp16"; the fit-time view policy and the
    seed its draws derive from — augmentation "none" | "geo" | "geo_photo";
    the gray-zone split that shaped the training set — "none" | "tag"; the
    prep-time image variant the crops were prepared under — a registered
    preprocessing.PREP_VARIANTS name). Every value is explicit; keys that do
    not apply to the entry are stored as null, never dropped, so one schema
    serves every entry and the completeness check keeps treating null as a
    legitimate value (two banks with the same recipe stay interchangeable).
    Only the framing pipeline version defaults, from framing.PIPELINE_VERSION.
    crop_side is None when the entry uses content-mode or no crop; tiled
    entries carry rotation=False (no rotation-registered scoring); aug_seed
    is null while augmentation is "none" (no views are drawn) and the
    integer seed otherwise — the policy name, the gray split and the
    prep variant are never null. A call still naming a retired FPS key
    raises, naming it: FPS mode was removed (use sequential)."""
    retired = sorted(RETIRED_FPS_KEYS & set(extra))
    if retired:
        raise ValueError(f"retired FPS recipe key(s) {', '.join(retired)}: FPS mode "
                         "was removed (use sequential)")
    if stream_cache not in (None, "fp16"):
        raise ValueError(f"unknown stream_cache {stream_cache!r} (allowed: None, 'fp16')")
    if extra:
        raise TypeError(f"unexpected recipe key(s) {', '.join(sorted(extra))}")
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
        "coreset_size": coreset_size,
        "coreset_epochs": coreset_epochs,
        "stream_cache": stream_cache,
        "augmentation": augmentation,
        "aug_seed": aug_seed if augmentation != "none" else None,
        "gray_split": gray_split,
        "prep_variant": prep_variant,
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
    forward's peak (at input_size 1696 one batch is ~2.2 GB). Each iteration
    is one builder epoch and is announced to the loader's dataset, so a
    view-configured fit streams epoch 1 clean and one fresh view per image
    per later epoch; datasets without an epoch channel are streamed as-is."""

    def __init__(self, extractor, loader, device):
        self.extractor, self.loader, self.device = extractor, loader, device
        self.patches_per_epoch = None
        self.epoch = 0

    def __iter__(self):
        self.epoch += 1
        set_epoch = getattr(self.loader.dataset, "set_epoch", None)
        if set_epoch is not None:
            set_epoch(self.epoch)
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


class StreamCache:
    """Disk-backed fp16 replay cache for a deterministic patch-feature stream
    (the builder seam's passes under the recipe's stream_cache key).

    Pass 1 pulls the source once, quantizes every batch to fp16 and hands it
    to a writer thread (bounded queue): the writer does the device-to-host
    copy, the buffered write, the fdatasync and the fadvise-DONTNEED — the
    cache's I/O never runs on the builder's thread, so the GPU pipeline
    (forward of batch k+1 overlapping batch k's coreset GEMMs) never drains
    for it. The queue bounds what is in flight (QUEUE_DEPTH fp16 batches on
    the GPU, one host batch being written): when the disk is slower than the
    extraction, put() blocks — backpressure, never unbounded memory. Every
    pass, including the first, consumes the same fp16-quantized values (pass
    1 yields the fp16 batch on the source device, later passes the fp16 host
    batches read back — fp16->fp32 is exact, so the builder upcasts
    identical bits), the passes agree bit for bit by construction and the
    bank stays a pure function of the data and the recipe. Later passes
    never touch the source again: the extractor runs once for the whole fit.

    Only sound for streams whose passes are identical (the fit path's
    augmentation "none"); a view-policy stream changes every pass and is
    refused one level up (MemoryBank.fit). The source must publish
    `patches_per_epoch` after its first batch (the _FeatureStream contract):
    the cache sizes the file from it, checks the free space with slack and
    allocates the blocks up front (os.posix_fallocate), so a mid-fit ENOSPC
    cannot split a fit across numeric policies — anything that cannot be
    honored fails loudly before the first batch is consumed, never a silent
    fp32 pass under an fp16 recipe. Batch boundaries are recorded as they
    stream and the replay reads them back, so the replay hands over exactly
    what pass 1 consumed; a writer failure surfaces on the producer's next
    enqueue and the fit aborts loudly. The replay reuses its pinned host
    buffers, so a consumer must convert each batch before pulling the next
    (the builder's blocking .to does exactly that). The cache is ephemeral:
    one file per fit, deleted on close."""

    SLACK = 1.25       # free-space headroom over the exact cache size
    QUEUE_DEPTH = 3    # fp16 batches in flight to the writer thread

    def __init__(self, source, cache_dir):
        self.source = source
        self.cache_dir = Path(cache_dir)
        self.path = self.cache_dir / f"stream-cache-{os.getpid()}-{id(self):x}.f16"
        self.file = None
        self.width = None
        self.counts = []
        self.rows_cached = 0
        self.bytes_written = 0
        self.passes = 0
        self.patches_per_epoch = None
        self.queue = None
        self.writer = None
        self.error = None

    def __iter__(self):
        self.passes += 1
        if self.passes == 1:
            return self._cache_pass()
        return self._replay_pass()

    def _open(self, batch):
        self.width = int(batch.shape[1])
        self.patches_per_epoch = getattr(self.source, "patches_per_epoch", None)
        if not self.patches_per_epoch:
            raise ValueError(
                "stream_cache 'fp16' needs the stream to publish patches_per_epoch "
                "after its first batch (the _FeatureStream contract): the cache "
                "sizes and preallocates the replay file from it, got "
                f"{self.patches_per_epoch!r}")
        needed = int(self.patches_per_epoch) * self.width * 2  # fp16: 2 bytes/element
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        free = shutil.disk_usage(self.cache_dir).free
        if free < needed * self.SLACK:
            raise ValueError(
                f"stream cache: {needed / 2**30:.1f} GiB needed for the fp16 replay "
                f"cache, {free / 2**30:.1f} GiB free in {self.cache_dir} — free space "
                "or fit with stream_cache=False")
        self.file = open(self.path, "wb")
        try:
            if hasattr(os, "posix_fallocate"):
                os.posix_fallocate(self.file.fileno(), 0, needed)
        except OSError as err:
            self._close_file()
            raise ValueError(
                f"stream cache: cannot preallocate {needed} bytes in {self.path} "
                f"({err}) — free space or fit with stream_cache=False") from err

    def _cache_pass(self):
        for batch in self.source:
            if self.file is None:
                self._open(batch)
            q = batch.to(dtype=torch.float16)
            batch = None  # release the fp32 batch before the next forward
            self._enqueue(q)
            self.counts.append(int(q.shape[0]))
            self.rows_cached += int(q.shape[0])
            yield q
            q = None  # release the fp16 batch before the next forward
        self._finish_pass()

    def _enqueue(self, q):
        if self.writer is None:
            self.queue = queue.Queue(maxsize=self.QUEUE_DEPTH)
            self.writer = threading.Thread(target=self._writer_loop,
                                           name="stream-cache-writer", daemon=True)
            self.writer.start()
        while True:  # bounded queue: block when the disk is the bottleneck,
            try:     # but never deadlock on a dead writer
                self.queue.put((q, int(q.shape[0])), timeout=5)
                return
            except queue.Full:
                self._check_writer()

    def _writer_loop(self):
        pinned = None
        try:
            while True:
                item = self.queue.get()
                if item is None:
                    return
                q, rows = item
                if q.is_cuda:  # D2H off the builder: pinned staging, DMA copy
                    if pinned is None or pinned.shape != q.shape:
                        pinned = torch.empty(q.shape, dtype=torch.float16, pin_memory=True)
                    pinned.copy_(q, non_blocking=True)
                    torch.cuda.synchronize()
                    arr = pinned.numpy()
                else:
                    arr = q.numpy()
                self.file.write(memoryview(arr.reshape(-1)))  # no tobytes copy
                self.bytes_written += rows * self.width * 2
                q = item = arr = None  # release the batch: the queue depth is
                                       # the only intended in-flight bound, not
                                       # the writer's frame across its next get()
        except BaseException as err:
            self.error = err

    def _put_sentinel(self):
        # the sentinel must never deadlock on a dead writer: a full queue
        # with no live consumer drains nothing, so bail out on the error
        # flag instead of blocking forever
        while True:
            try:
                self.queue.put(None, timeout=5)
                return
            except queue.Full:
                if self.error is not None:
                    return

    def _finish_pass(self):
        if self.writer is not None:
            self._put_sentinel()
            self.writer.join()
            self.writer = None
            self.queue = None
            self._check_writer()
            self._close_file()

    def _check_writer(self):
        if self.error is not None:
            raise RuntimeError(f"stream cache writer failed: {self.error}") from self.error

    def _replay_pass(self):
        with open(self.path, "rb") as f:
            bufs = {}  # rows -> reusable host buffer (pinned where CUDA is)
            pin = torch.cuda.is_available()
            for rows in self.counts:
                if rows not in bufs:
                    bufs[rows] = torch.empty(rows * self.width,
                                             dtype=torch.float16, pin_memory=pin).numpy()
                buf = bufs[rows]
                got = f.readinto(memoryview(buf))
                if got != rows * self.width * 2:
                    raise RuntimeError(
                        f"stream cache: {self.path} is truncated "
                        f"({got} of {rows * self.width * 2} bytes) — delete it and refit")
                # the builder's .to(device, dtype) is a blocking copy, so the
                # buffer is free for reuse by the time consume returns
                yield torch.from_numpy(buf.reshape(rows, self.width))

    def _close_file(self):
        if self.file is not None:
            self.file.close()
            self.file = None

    def close(self):
        """Delete the cache file — the replay cache is ephemeral fit state."""
        if self.writer is not None:  # abandoned mid-pass: stop the writer
            self._put_sentinel()
            self.writer.join()
            self.writer = None
            self.queue = None
        self._close_file()
        self.path.unlink(missing_ok=True)


class MemoryBank:
    """Coreset-subsampled patch memory bank with k-NN image scoring and the
    two-step support search behind the reweighting pool."""

    def __init__(self, device=None):
        self.device = device or DEVICE
        self.bank = None
        self.meta = {}

    @torch.no_grad()
    def fit(self, extractor, loader, *, recipe, stream_cache_dir=None):
        """Fit the memory bank from `loader` with the sequential builder.

        The bank recipe (bank_recipe output) is required and becomes the bank
        meta, adding only the post-fit derived counters. The extracted patch
        batches stream straight through the builder seam — no patch pool ever
        exists, and bank content is a deterministic function of the
        manifest-ordered data and the recipe. An augmented recipe (policy
        "geo"/"geo_photo") configures the fit dataset to stream the fit-time
        views: epoch 1 the clean prepared originals, epochs 2+ one fresh view
        per image per epoch, in manifest order, drawn from the recipe's
        aug_seed — the scoring path's loaders are never configured, so it
        never sees a view. With `stream_cache_dir` set and the recipe's
        stream_cache key, the builder streams through an fp16 replay cache
        (StreamCache): the backbone extracts once and the passes replay the
        cached batches, so the pass-to-pass bit agreement holds by
        construction; the cache file is ephemeral and deleted when the fit
        returns. The builder replays the stream once per epoch, so an
        uncached pass re-runs loader -> extractor (_FeatureStream) instead of
        holding every patch in host memory; cuDNN is pinned deterministic for
        the fit so the passes agree bit for bit.
        `stream_cache_dir` names the directory for the ephemeral cache file
        (the banks dir: a data disk with the space the fit needs)."""
        if recipe["stream_cache"] is not None and recipe["augmentation"] != "none":
            raise ValueError(
                f"stream_cache {recipe['stream_cache']!r} replays one identical stream "
                f"every builder pass: it cannot serve the augmentation policy "
                f"{recipe['augmentation']!r}, whose views change per pass")
        ds = getattr(loader, "dataset", None)
        if hasattr(ds, "set_view"):
            ds.set_view(recipe["augmentation"], recipe["aug_seed"])
        elif recipe["augmentation"] != "none":
            raise ValueError(
                f"augmentation {recipe['augmentation']!r} needs a view-capable fit "
                f"dataset (PocImageDataset), got {type(ds).__name__}")
        # cuDNN may pick nondeterministic kernels; each epoch re-extracts,
        # so the passes must agree bit for bit for the bank to be a pure
        # function of data + recipe.
        flags = torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark
        torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
        try:
            stream = _FeatureStream(extractor, loader, self.device)
            self.bank, self.meta = sequential_coreset(stream, recipe, self.device,
                                                      stream_cache_dir=stream_cache_dir)
        finally:
            torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = flags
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
        `temp_budget` elements (65536-row steps against a 4096 bank, ~1.1 GB
        fp32 each — a cdist block costs ~1.06x its output, measured; the GEMMs
        are already bandwidth-saturated at this size, so the budget stays at
        2^28 and the spare VRAM goes to the batch instead)."""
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
