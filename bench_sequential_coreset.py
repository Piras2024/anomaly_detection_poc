#!/usr/bin/env python3
"""Benchmark for the sequential coreset builder's replace phase: where the
time goes, and what chunked evaluation and/or random projection would save.

Run on the GPU box (synthetic features, no dataset tree needed):

    python bench_sequential_coreset.py
    python bench_sequential_coreset.py --size 4096 --repl-frac 0.0005,0.005

Measures, per variant x feature dim:
  check  us per streamed patch that is NOT swapped in (the common case)
  repl   us per patch that IS swapped in
for
  per-patch  the current builder loop (one NN query + one host sync per patch)
  chunked    prototype: one GEMM per chunk of patches against the bank, a host
             sync only when a replacement happens; on a replacement, only the
             replaced bank column is recomputed for the rest of the chunk
and D=1536 (layer2+layer3) vs D=128 (random-projection target, Amazon-style).
Then projects the replace-phase time per epoch at input_size 1024 / 1696
(forward passes NOT included) for a few replacement fractions. Read the real
fraction off a fitted bank's meta: replacements / patches_seen.

Before timing, it checks patchcore.sequential_coreset (chunked since ticket
06) against the per-patch reference builder on a small clustered stream:
same bank? same replacement count? A mismatch means GEMM vs per-row rounding
flipped a near-tie comparison on this device. Diagnostic tool, not part of the study
pipeline.
"""
import argparse
import os
import time

os.environ.setdefault("TQDM_DISABLE", "1")  # silence the builder's bars in the verify step

import torch

from patchcore import _row_sq_norms, _sq_dist_to_point, chunked_cdist_min, sequential_coreset

INF = float("inf")


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


# ---------------------------------------------------------------- builder state
def init_state(bank):
    dist = torch.cdist(bank, bank)
    dist.fill_diagonal_(INF)
    return dist, _row_sq_norms(bank)


def closest_pair(dist):
    flat = int(dist.argmin())
    return flat // dist.shape[0], float(dist.view(-1)[flat])


def replace(bank, a2, dist, i, p):
    bank[i] = p
    a2[i] = (p * p).sum()
    dist[i] = _sq_dist_to_point(bank, a2, p).clamp_min_(0).sqrt_()
    dist[:, i] = dist[i]
    dist[i, i] = INF


# ------------------------------------------------------------- replace passes
def per_patch_pass(bank, a2, dist, stream):
    """The current builder's replace phase, verbatim in behavior."""
    pair, n_rep = None, 0
    for p in stream:
        if pair is None:
            pair = closest_pair(dist)
        i, d_min = pair
        if float(chunked_cdist_min(p.view(1, -1), bank)) > d_min:
            replace(bank, a2, dist, i, p)
            pair, n_rep = None, n_rep + 1
    return n_rep


def chunked_pass(bank, a2, dist, stream, chunk=4096):
    """Chunked prototype: same decisions in the same order, modulo rounding.
    The bank only changes on a replacement, so between replacements the NN
    distances of a whole chunk come from one GEMM; the first patch beyond the
    closest-pair distance is found with one host sync."""
    pair, n_rep = None, 0
    for s in range(0, stream.shape[0], chunk):
        c = stream[s:s + chunk]
        d = torch.cdist(c, bank, compute_mode="use_mm_for_euclid_dist").clamp_min_(0)
        nn, nn_idx = d.min(dim=1)
        pos = 0
        while pos < c.shape[0]:
            if pair is None:
                pair = closest_pair(dist)
            i, d_min = pair
            hits = (nn[pos:] > d_min).nonzero()
            if hits.numel() == 0:
                break
            k = pos + int(hits[0])
            p = c[k]
            replace(bank, a2, dist, i, p)
            pair, n_rep = None, n_rep + 1
            pos = k + 1
            if pos == c.shape[0]:
                break
            # bank column i changed: refresh it for the rest of the chunk
            col = torch.cdist(c[pos:], p.view(1, -1),
                              compute_mode="use_mm_for_euclid_dist").squeeze(1).clamp_min_(0)
            d[pos:, i] = col
            sub_nn, sub_idx = nn[pos:], nn_idx[pos:]
            lost = sub_idx == i  # rows whose nearest neighbor was the evicted point
            better = col < sub_nn
            sub_nn = torch.where(better, col, sub_nn)
            sub_idx = torch.where(better, torch.full_like(sub_idx, i), sub_idx)
            rows = lost.nonzero().squeeze(1)
            if rows.numel():
                m, mi = d[pos:][rows].min(dim=1)
                sub_nn[rows], sub_idx[rows] = m, mi
            nn[pos:], nn_idx[pos:] = sub_nn, sub_idx
    return n_rep


def per_patch_builder(stream, size, epochs):
    """The pre-ticket-06 builder (fill + one-patch-at-a-time replace +
    epochs): the reference the decision check holds the current, chunked
    patchcore.sequential_coreset to."""
    bank = stream[:size].clone()
    if stream.shape[0] <= size:
        return bank, 0, 1
    dist, a2 = init_state(bank)
    total, run = 0, 0
    for e in range(epochs):
        run += 1
        src = stream[size:] if e == 0 else stream
        n = per_patch_pass(bank, a2, dist, src)
        total += n
        if n == 0:
            break
    return bank, total, run


# --------------------------------------------------------------------- verify
def verify(device, size, dim, n, epochs, chunk):
    g = torch.Generator(device="cpu").manual_seed(0)
    centers = torch.randn(64, dim, generator=g)
    x = centers[torch.randint(0, 64, (n,), generator=g)] + 0.5 * torch.randn(n, dim, generator=g)
    x = x.to(device)
    recipe = {"coreset_size": size, "coreset_epochs": epochs}
    ref_bank, ref_reps, ref_run = per_patch_builder(x, size, epochs)
    got_bank, meta = sequential_coreset(list(x.split(4096)), recipe, device, chunk=chunk)
    same = torch.equal(ref_bank, got_bank)
    print(f"verify (size={size}, D={dim}, {n} patches, {device.type}): "
          f"per-patch reference {ref_reps} replacements / {ref_run} epochs | "
          f"patchcore.sequential_coreset {meta['replacements']} / {meta['epochs_run']} | "
          f"identical bank: {same}")
    if ref_reps == 0:
        print("  warning: the stream made no replacements, the check is weak")
    if not same:
        diff = (ref_bank != got_bank).any(dim=1).sum().item()
        print(f"  {diff}/{size} bank rows differ: rounding flipped near-tie comparisons")


# ---------------------------------------------------------------------- timing
def timed(fn, device):
    sync(device)
    t = time.perf_counter()
    out = fn()
    sync(device)
    return time.perf_counter() - t, out


def bench(device, size, dim, n_check, n_rep, chunk):
    g = torch.Generator(device="cpu").manual_seed(1)
    base = torch.randn(size, dim, generator=g).to(device)
    # "check" patches: near-copies of bank points -> NN distance << closest pair -> no swap
    near = (base[torch.randint(0, size, (n_check,), generator=g).to(device)]
            + 1e-3 * torch.randn(n_check, dim, generator=g).to(device))
    # "repl" patches: far outside the bank -> every one is swapped in
    far = 10.0 * torch.randn(n_rep, dim, generator=g).to(device)

    out = {}
    for name, fn in (("per-patch", per_patch_pass),
                     ("chunked", lambda b, a, d, s: chunked_pass(b, a, d, s, chunk))):
        n_c = n_check if name == "chunked" else min(n_check, 5000)
        row = {}
        for kind, stream in (("check", near[:n_c]), ("repl", far)):
            bank = base.clone()
            dist, a2 = init_state(bank)
            fn(bank, a2, dist, stream[:50])  # warmup
            bank = base.clone()
            dist, a2 = init_state(bank)
            secs, reps = timed(lambda: fn(bank, a2, dist, stream), device)
            expect = 0 if kind == "check" else stream.shape[0]
            assert reps == expect, f"{name}/{kind}: {reps} replacements, expected {expect}"
            row[kind] = 1e6 * secs / stream.shape[0]
        out[name] = row
    return out


def fmt_time(s):
    return f"{s / 3600:.1f} h" if s >= 3600 else f"{s / 60:.1f} min" if s >= 60 else f"{s:.0f} s"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--size", type=int, default=8192, help="coreset_size")
    ap.add_argument("--dims", default="1536,128", help="feature dims to time (1536 = layer2+3)")
    ap.add_argument("--chunk", type=int, default=4096, help="chunked prototype: patches per GEMM")
    ap.add_argument("--n-check", type=int, default=100_000, help="non-swapping patches to time")
    ap.add_argument("--n-rep", type=int, default=300, help="swapping patches to time")
    ap.add_argument("--train-images", type=int, default=480, help="train images per epoch")
    ap.add_argument("--repl-frac", default="0.0001,0.001,0.01",
                    help="replacement fractions for the projection (replacements/patches_seen)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--skip-verify", action="store_true")
    args = ap.parse_args()
    device = torch.device(args.device)
    dims = [int(d) for d in args.dims.split(",")]
    fracs = [float(f) for f in args.repl_frac.split(",")]

    name = torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"
    print(f"device: {name} | coreset_size {args.size} | chunk {args.chunk}\n")
    if not args.skip_verify:
        verify(device, size=512, dim=1536, n=20_000, epochs=3, chunk=args.chunk)
        print()

    results = {}
    for dim in dims:
        r = bench(device, args.size, dim, args.n_check, args.n_rep, args.chunk)
        for variant, row in r.items():
            results[(variant, dim)] = row
            print(f"{variant:>9} D={dim:<5} check {row['check']:9.2f} us/patch | "
                  f"repl {row['repl']:9.1f} us/replacement")
    print()

    print(f"replace-phase time per epoch ({args.train_images} train images, stride 8, "
          "forward passes not included):")
    sizes = {1024: (1024 // 8) ** 2, 1696: (1696 // 8) ** 2}
    header = "variant              " + "".join(
        f"| {s} @ {f:g} ".ljust(22) for s in sizes for f in fracs)
    print(header)
    for (variant, dim), row in results.items():
        cells = []
        for s, per_img in sizes.items():
            p = args.train_images * per_img
            for f in fracs:
                secs = 1e-6 * p * ((1 - f) * row["check"] + f * row["repl"])
                cells.append(f"| {fmt_time(secs)} ".ljust(22))
        print(f"{variant} D={dim}".ljust(21) + "".join(cells))


if __name__ == "__main__":
    main()
