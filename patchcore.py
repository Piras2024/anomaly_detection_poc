#!/usr/bin/env python3
"""Self-contained PatchCore implementation on torch/torchvision (POC §4).

Same algorithm as the notebook it was extracted from (Roth et al., CVPR 2022):
frozen ImageNet backbone -> concat patch embeddings from the configured layers
(upsampled to a common grid) + 3x3 avg-pool neighborhood aggregation ->
bounded patch pool (RAM guard) -> greedy farthest-point coreset -> memory bank.
Test patches are scored by chunked exact k-NN distance to the bank.

Grayscale input is replicated to 3 ImageNet-normalized channels (data are
8-bit gray). Memory banks are saved with metadata (backbone, layers, tiling
mode); `load_bank(expected_meta=...)` validates them so a bank can never be
scored with a mismatched extractor.

Import-safe: no module-level side effects (device query only). Call `set_seed`
once from the entry point.
"""
import os
import random
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import pandas as pd
from PIL import Image
from tqdm.auto import tqdm

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from torch.utils.data import Dataset

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

POOL_MAX_GPU, POOL_MAX_CPU = 500_000, 100_000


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
    """Gray PNGs (optional registered crop) resized to a square input, 3-channel
    normalized. Returns (tensor, positional index)."""

    def __init__(self, rows, input_size, root, mean=None, std=None,
                 frame_w=2592, frame_h=1944):
        self.rows = list(rows.itertuples())
        self.size = input_size
        self.root = Path(root)
        self.mean = MEAN if mean is None else mean
        self.std = STD if std is None else std
        self.frame_w, self.frame_h = frame_w, frame_h

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        img = Image.open(self.root / r.rel_path).convert("L")
        w = getattr(r, "crop_w", float("nan"))
        if pd.notna(w) and w > 0:
            x, y = int(r.crop_x), int(r.crop_y)
            img = img.crop((x, y, min(self.frame_w, x + int(w)), min(self.frame_h, y + int(w))))
        img = img.resize((self.size, self.size), Image.BILINEAR)
        arr = np.asarray(img, dtype=np.float32) / 255.0
        t = torch.from_numpy(arr).unsqueeze(0).repeat(3, 1, 1)
        return (t - self.mean) / self.std, i


class PatchFeatureExtractor(nn.Module):
    """Frozen timm-style torchvision backbone; concat of the requested layers
    upsampled to a common grid + 3x3 avg-pool aggregation (paper §3.1).
    layer2+layer3 -> stride 8, layer1+layer2 -> stride 4 (Lever 1)."""

    ORDER = ["layer1", "layer2", "layer3", "layer4"]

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
        return F.avg_pool2d(torch.cat(feats, 1), 3, stride=1, padding=1)


def chunked_cdist_min(a, b, chunk=4096):
    """Min euclidean distance of each row of a to all rows of b, chunked."""
    mins = []
    for i in range(0, b.shape[0], chunk):
        mins.append(torch.cdist(a, b[i:i + chunk], compute_mode="use_mm_for_euclid_dist").min(dim=1).values.clamp_min_(0))
    return torch.stack(mins).min(dim=0).values


def pool_cap(feat_dim, pool_max, device=None):
    """Effective pool size: deterministic GPU memory guard.

    Uses a fixed fraction of *total* device memory instead of free memory, so
    the same card + feat_dim + pool_max always yield the same pool and a bank
    key fully describes its content. Two caveats:
    - fit only with an otherwise idle GPU: the fixed budget is not given back
      if another process holds VRAM (banks are cached, so fits are rare);
    - a different GPU model may resolve a different cap (recorded post-fit as
      pool_patches in the bank metadata)."""
    device = device or DEVICE
    if device.type != "cuda":
        return pool_max
    total_b = torch.cuda.get_device_properties(device).total_memory
    cap = int((total_b * 0.45) // (4 * max(1, feat_dim)))
    return max(4096, min(pool_max, cap))


def greedy_coreset(pool, ratio=0.1):
    """Greedy farthest-point coreset (documented approximation of paper §3.2)."""
    n_sel = max(1, int(pool.shape[0] * ratio))
    start = torch.cdist(pool, pool.mean(0, keepdim=True), compute_mode="use_mm_for_euclid_dist").argmax()
    sel = [int(start)]
    d = chunked_cdist_min(pool, pool[start:start + 1])
    for _ in tqdm(range(n_sel - 1), desc="coreset", leave=False):
        j = int(d.argmax())
        sel.append(j)
        d = torch.minimum(d, chunked_cdist_min(pool, pool[j:j + 1]))
    return pool[torch.tensor(sel)]


class MemoryBank:
    """Coreset-subsampled patch memory bank with k-NN image scoring."""

    def __init__(self, device=None):
        self.device = device or DEVICE
        self.bank = None
        self.meta = {}

    @torch.no_grad()
    def fit(self, extractor, loader, coreset_ratio=0.1, pool_max=POOL_MAX_CPU, extra_meta=None, seed=0):
        rng = np.random.default_rng(seed)
        feats, pool_eff = [], None
        for x, _ in tqdm(loader, desc="patch features", leave=False):
            f = extractor(x.to(self.device))
            B, D, h, w = f.shape
            f = f.permute(0, 2, 3, 1).reshape(B, h * w, D).cpu().numpy()
            if pool_eff is None:
                pool_eff = pool_cap(D, pool_max, self.device)
            k = max(1, min(h * w, pool_eff // max(1, len(loader.dataset))))
            for j in range(B):
                idx = rng.choice(h * w, size=min(k, h * w), replace=False)
                feats.append(f[j, idx])
        if self.device.type == "cuda" and feats:
            torch.cuda.empty_cache()
        pool = torch.from_numpy(np.concatenate(feats)[:pool_eff].astype(np.float32)).to(self.device)
        self.bank = greedy_coreset(pool, ratio=coreset_ratio)
        self.meta = dict(pool_patches=int(pool.shape[0]), bank_patches=int(self.bank.shape[0]),
                         ratio=coreset_ratio, pool_seed=seed, layers=list(extractor.layers), backbone=extractor.backbone,
                         **(extra_meta or {}))
        print("memory bank:", self.meta)
        return self

    @torch.no_grad()
    def score_image(self, f):
        D, h, w = f.shape
        x = f.reshape(D, h * w).T
        return chunked_cdist_min(x, self.bank).reshape(h, w).cpu().numpy()


def save_bank(bank, path):
    torch.save({"bank": bank.bank.cpu(), "meta": bank.meta}, path)


def load_bank(path, device=None, expected_meta=None):
    """Load a saved bank; when expected_meta is given, fail loudly on any
    mismatch (backbone/layers/tiling) instead of silently scoring with a
    mismatched extractor."""
    device = device or DEVICE
    saved = torch.load(path, map_location=device)
    bank = MemoryBank(device)
    bank.bank = saved["bank"].to(device)
    bank.meta = saved.get("meta", {})
    for k, v in (expected_meta or {}).items():
        got = bank.meta.get(k)
        if isinstance(v, (list, tuple)) and isinstance(got, (list, tuple)):
            ok = list(v) == list(got)
        else:
            ok = got == v
        if not ok:
            raise ValueError(f"{path}: bank was fit with {k}={got!r}, expected {v!r} "
                             f"— refit with force_refit=True or delete the bank file")
    print("loaded bank:", path, tuple(bank.bank.shape))
    return bank
