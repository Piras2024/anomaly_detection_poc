#!/usr/bin/env python3
"""Peak-VRAM probe for the configured forward/k-NN/coreset caps.

Run with the GPU idle (the night's free_vram discipline): per design config,
pushes one synthetic batch through the production sequence — backbone
forward -> permute-rows copy (the fit stream's / score_batch's patch-row
layout) -> batched k-NN — and prints torch peak-allocated per phase, plus
the coreset replace-phase GEMM peak at SEQ_CHUNK. No data needed, nothing
written. OOM is caught per config: a config that OOMs needs more free VRAM
than the machine currently has, not a code change.

    just probe_vram
"""
import gc
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "seqpatchcore"))  # i moduli pipeline stanno in seqpatchcore/

import torch

from patchcore import (
    DEVICE,
    SEQ_CHUNK,
    MemoryBank,
    PatchFeatureExtractor,
    forward_batch_size,
)

BACKBONE = "wide_resnet50_2"
BANK_ROWS = 8192
DESIGNS = [
    ("c5", 448, ("layer2", "layer3")),
    ("c6", 768, ("layer1", "layer2")),
    ("c4g1024", 1024, ("layer2", "layer3")),
    ("L123@1024", 1024, ("layer1", "layer2", "layer3")),
    ("c4g1696", 1696, ("layer2", "layer3")),
    ("c4g1696L123", 1696, ("layer1", "layer2", "layer3")),
]


def probe(name, size, layers):
    batch = forward_batch_size(size, layers)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    try:
        ex = PatchFeatureExtractor(BACKBONE, layers).to(DEVICE).eval()
        x = torch.randn(batch, 3, size, size, device=DEVICE)
        with torch.no_grad():
            f = ex(x)
        fwd = torch.cuda.max_memory_allocated() / 2**30
        B, D, h, w = f.shape
        bank = MemoryBank()
        bank.bank = torch.randn(BANK_ROWS, D, device=DEVICE)
        # fit phase: the stream's patch-rows copy (f is released right after)
        torch.cuda.reset_peak_memory_stats()
        rows = f.permute(0, 2, 3, 1).reshape(B * h * w, D)
        fit_peak = torch.cuda.max_memory_allocated() / 2**30
        del rows
        # scoring phase: score_batch(f) with f kept alive (pool_score reads it)
        torch.cuda.reset_peak_memory_stats()
        with torch.no_grad():
            bank.score_batch(f)
        score_peak = torch.cuda.max_memory_allocated() / 2**30
        full = max(fwd, fit_peak, score_peak)
        free, total = torch.cuda.mem_get_info()
        print(f"{name:12s} S={size:4d} L={'+'.join(l[-1] for l in layers)} batch={batch:2d} "
              f"| fwd {fwd:5.2f} GiB | fit {fit_peak:5.2f} GiB | score {score_peak:5.2f} GiB "
              f"| worst {full:5.2f} GiB | free after {free / 2**30:5.2f} / {total / 2**30:.2f} GiB")
        del ex, x, f, bank
    except torch.cuda.OutOfMemoryError:
        print(f"{name:12s} S={size:4d} L={'+'.join(l[-1] for l in layers)} batch={batch:2d} "
              f"| OOM at {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB — needs a freer GPU")
    gc.collect()
    torch.cuda.empty_cache()


def probe_replace_phase():
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    bank = torch.randn(BANK_ROWS, 1536, device=DEVICE)
    c = torch.randn(SEQ_CHUNK, 1536, device=DEVICE)
    d = torch.cdist(c, bank, compute_mode="use_mm_for_euclid_dist")
    print(f"replace phase: SEQ_CHUNK={SEQ_CHUNK} -> peak "
          f"{torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")
    del bank, c, d
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    free, total = torch.cuda.mem_get_info()
    print(f"GPU: {torch.cuda.get_device_name(0)} | {total / 2**30:.1f} GiB | free at start "
          f"{free / 2**30:.1f} GiB — idle-GPU numbers only are meaningful")
    for name, size, layers in DESIGNS:
        probe(name, size, layers)
    probe_replace_phase()
