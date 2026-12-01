# Spec — Memory-bank creation & scoring: quality + speed improvements

Status: needs-triage

Analysis of the current hot paths (`patchcore.py`, `scoring.py`, `runner.py`) against
the fit metas and tqdm rates from the night runs (patches_seen 18–87 M, epochs_run 5,
~0.5–0.7 M patch/s).

## Where the time actually goes

- The fit re-runs loader → PNG decode → warp → resize → backbone forward once per
  coreset epoch (`_FeatureStream.__iter__`, patchcore.py:454). With `augmentation: "none"`
  (the leader configs), epochs 2–5 re-extract bit-identical clean features — ~80 % of
  fit time recomputes the same tensors.
- Scoring: `num_workers=0` loaders (patchcore.py:147) serialize CPU prep against GPU
  work; the train-good pass (runner.py:402) re-preps every train image a second time.
- `_score_rows_global` transfers every full map to host (scoring.py:180), then runs a
  per-image Python loop of `ndimage.gaussian_filter` + `pool_score` (scoring.py:182–190);
  the runner only keeps `keep_maps` maps (runner.py:409–418), so every other map is
  transferred, smoothed, and discarded (GBs of host RAM per night at 1696).

## Memory-bank creation — improvements

### Speed

1. **Cache the epoch-1 patch stream, replay for epochs 2+** when `augmentation == "none"`.
   17 M patches × D=768 fp16 ≈ 26 GB on disk (or pinned host RAM), streamed back at
   NVMe speed instead of re-running the backbone 4 more times. ~5× fit cut. Does not
   apply to augmented fits (fresh views per epoch) — gate on the policy. Recipe-key it.
2. **`num_workers=0` → 4–8 + `pin_memory`** in `poc_image_loader`. Decode+warp+resize
   (~100–300 ms/image) currently runs serially with the GPU forward. Workers preserve
   manifest order with `shuffle=False`, so the pure-function-of-data+recipe contract holds.
3. **Prepared-frame cache (uint8 npy)** keyed by
   `(rel_path, pipeline_version, crop rect, rotation, prep_variant, input_size)`.
   `load_frame` is pure → content-addressable. ~0.6 MB/image at 768², amortizes prep
   across fit epochs, across designs in a night sweep, and between fit and both
   scoring passes (val/test/gray + train-good).
4. **Numeric throughput**: `torch.inference_mode()` instead of `no_grad` in
   `_FeatureStream`, `channels_last`, bf16 autocast for the extractor — 1.5–3× on
   tensor cores. `torch.compile(extractor)` another 1.2–2× (pad the tail batch for
   static shapes).
5. **Re-examine the epoch cap**: epoch 4 still had replacements (meta
   `replacements: 76698`, cap 5). Late-epoch replacements are likely metrically
   irrelevant — A/B at `coreset_epochs=3` is a free 40 % cut on the non-cached path.
6. Replace-phase internals (`_SeqState.replace_chunk`) are fine: ~100k host syncs ≈
   seconds against hours of extraction. Do not touch.

### Quality

- **Bank coverage**: 8192 entries vs ~3.5 M patches/epoch ≈ 0.2 % subsample;
  `score_train.ipynb` already flags a "coverage gap" tail. The pairwise matrix is the
  only cap (|M|² fp32: 8192 → 268 MB, 16384 → 1 GB, 32768 → 4 GB — all feasible).
  Build a coverage curve (NN-distance distribution of held-out train patches vs bank
  size) to find the knee empirically.
- **Stratified fill**: the fill phase takes the first `size` patches in stream order;
  nothing guarantees per-image representation. Fill round-robin per image (replace
  rule unchanged) to bound worst-case per-image coverage for free.

## Scoring — improvements

### Speed

1. **Precompute bank squared norms once**, score with the explicit GEMM form
   (`a2 − 2ab + b2`) instead of `torch.cdist` per call in `chunked_cdist_min/knn` —
   cdist re-derives `b`'s norms every call. Same shape as `_SeqState`/`_sq_dist_to_point`
   in the fit. Fuse with fp16 GEMM + fp32 accumulate for ~2× on the k-NN block.
2. **Keep maps on GPU through pooling**: batched separable-conv gaussian smoothing,
   pool (max/topk/toppct) on GPU, one scalar per image to host. Removes the per-image
   Python loop, CPU smoothing, and ~700 KB/image transfers at 1696.
3. **Lazy `cmap`**: the seam always materializes the full map per record but the
   runner keeps only `keep_maps` — a lazy/generate-on-demand cmap (or fp16-at-rest)
   preserves the contract and cuts transfer + RAM.
4. **Raise the scoring batch at 1696**: quadratic scaling gives batch 3, leaving the
   GPU idle under inference; 8–12 fits with bf16 + inference_mode. Latency
   attribution already divides by batch size.
5. **Share extraction across designs**: group designs sharing
   `(backbone, layers, input_size, rotation, prep_variant, crop)` and score all their
   banks per forward; or cache the raw distance map per `(bucket, bank)` fp16 on disk
   so re-pooling / re-sigma / re-threshold runs (the "rescore-only" sections,
   systematized) cost almost nothing. Pool and sigma are post-map; only
   `patch_num_neighbors` and the bank change the map itself.
6. faiss-GPU / approximate k-NN: **not worth it** at bank 8192 — the exact GEMM is
   already near memory-bandwidth-bound. Revisit past ~100k bank entries.

### Quality

- **Score-time ring masking**: the regional notebooks mask at fit time (refit + new
  bank per variant). The same `PATCH_GRID` ring mask applied at *score* time (ignore
  out-of-ring patches before pooling) gives background suppression with zero refits —
  one bank, many mask variants, comparable through the same seam.
- Already have the good-tail levers (k-NN mean smoothing, topk/toppct pools, reweight).
  Next levers if quality plateaus: per-layer feature normalization before concat, and
  a soft-max (Gaussian-weighted) pool between `max` and `topk`.

## Cross-cutting caveat

The numeric changes (bf16, TF32, compile) change bits, so calibrated thresholds
(p95 val-good) shift with them. Add the numeric policy as a recipe key
(e.g. `"amp": "bf16"`) so `load_bank` fails loudly on mismatch instead of silently
comparing scores across numeric paths.

## Ranked quick wins

| Change | Where | Expected effect | Risk |
|---|---|---|---|
| Cache epoch-1 features (aug=none) | `MemoryBank.fit` / `_FeatureStream` | ~5× fit | Low — recipe-key it |
| `num_workers=4–8` + pin | `poc_image_loader` | 1.5–3× on prep-bound passes | Near zero |
| Prepared-frame uint8 cache | `load_frame` wrapper | Amortizes prep across everything | Low — content-keyed |
| GPU smoothing + pooling, lazy cmap | `scoring.py` global path | Removes per-image loop + transfers | Contract tweak on `cmap` |
| Precomputed bank norms + fp16 GEMM | `chunked_cdist_min/knn` | ~2× k-NN block | Threshold recalibration |
| bf16/channels_last/inference_mode | extractor forward | 1.5–3× forward | Recipe-versioned |
| `coreset_epochs=3` A/B | `PocConfig` | ~40 % fit on non-cached path | Metric-neutral, verify |
| Bank-size coverage sweep (8k→32k) | study | Potential recall upside | \|M\|² memory |

The first three compound: with a frame cache and a feature cache, a 5-epoch fit
becomes one extraction pass plus a fast replay, and night sweeps stop re-paying prep
entirely.

## Comments

**2026-12-01 — quick win 1 implemented (fp16 epoch-1 replay cache):** `patchcore.StreamCache`
(builder-owned, ephemeral file, deleted on fit return) + recipe key `stream_cache`
(None | "fp16") + `PocConfig.stream_cache: bool = True` mapped in `bank_recipe_for`
(fp16 only for `augmentation="none"`; a view-policy stream is never cached — the fit
refuses the combination). `runner.run` passes `stream_cache_dir=banks_dir`. All-or-nothing:
space check + `posix_fallocate` before the first batch, loud errors instead of silent
fp32 fallback. Tests: `tests/test_stream_cache.py` (10), recipe/cache-path tests updated;
suite 364 passed (2 pre-existing night_run PLAN-drift failures, untouched by this change).
Consequences: one-time bank invalidation (every saved bank fails the recipe completeness
check → refit once); masked-stream cells in the regional notebooks need
`stream_cache_dir=...` on their direct `sequential_coreset` calls or
`stream_cache=False`; the merged fit (~105 GiB fp16 stream) exceeds the 67 GiB free disk
→ free space or `stream_cache=False` for that block.

**2026-12-01 — quick win 2 implemented (workerized prep pipeline):** `poc_image_loader`
gained `workers` (default `LOADER_WORKERS = 8`, env-override `POC_LOADER_WORKERS`,
0 = historical single-process), `pin_memory` on when CUDA is, and a `worker_init_fn`
clamping each worker to one torch thread. Manifest order preserved; views stay
per-(image, epoch) — worker-agnostic; the epoch announced before each loader iteration
reaches the freshly forked workers. Latency scope untouched (prep was already outside
the measured window). Tests: order/views/epoch parity workers=0 vs 4 + multi-worker
fit bit-identity (`test_augmented_epoch_stream.py`); mini_pytest forces
POC_LOADER_WORKERS=0 for the offline suite; e2e smoke re-run green with 8 real workers.

**2026-12-01 — pass-1 regression fixed (async writer thread):** the synchronous
write-through blocked the builder per batch (device sync + 0.4 GB D2H + file write +
fdatasync), which is what made the first epoch slower. Now pass 1 yields the fp16 batch
on the source device and a writer thread (bounded queue, depth 3) does D2H into pinned
staging + write; per-batch fdatasync/fadvise were dropped (kernel flushes in background,
queue backpressure throttles correctly). Space guard tightened SLACK 1.1 → 1.25. The
replay reads into reused pinned host buffers (fast blocking H2D in the builder; buffers
alias, consumers must convert before pulling — the builder's blocking .to does).
Micro-bench (GPU, 1696/L23-shaped batches): pass1 cached ≈ uncached (+8%, was ~2-4×
slower); replay ≈ read-bound at ~1.7 GB/s (still ≥2× under the uncached pass at real
scale). Suite 367 passed; new test: writer failure surfaces on the producer + cleanup
(the test exposed and fixed a sentinel-put deadlock on a dead writer).

**2026-12-01 — VRAM headroom spent on the forward batch (quick win 4, fp32-only
variant):** the loader batch was pinned at the conservative 8 @ 1024 envelope while the
runs peaked at ~half of the 11.6 GiB card. `forward_batch_size(input_size, layers)`
replaces the quadratic formula with two pure-function-of-the-design VRAM caps:
FORWARD_ACT_UNITS (activations, batch × size² — the historical 8 @ 1024 envelope raised
to 12 @ 1024) and FORWARD_FEATURE_BYTES (3.9 GiB on the patch-feature tensor — the
tensor and its permute-rows copy coexist transiently at 2×, and this cap is what holds
the stride-4 L123 designs at their known-good batch, 8 @ 1024 / 3 @ 1696, the corner
that already OOM-ait once). Measured design points: 12 @ 1024, 21 @ 768, 63 @ 448,
4 @ 1696 for the layer2-first designs (+33-50% images per forward), L123 unchanged.
`poc_image_loader` gained `layers` (runner + scoring pass `cfg["layers"]`); k-NN
`temp_budget` 2^28 → 2^29 (cdist block ≈ 1.06× its output, measured) and `SEQ_CHUNK`
4096 → 16384 (replace-phase peak 0.27 → 0.79 GiB, measured) — both explicitly
speed/memory knobs outside the recipe. Probe peaks on the idle GPU (probe_vram.py +
`just probe_vram`): thin designs ≤ 4.1 GiB worst, c6 6.05 GiB, the L123 corners
8.87/9.08 GiB — all with ≥ 2.5 GiB margin. Two caveats, both pre-existing contracts:
batch size is not a recipe key, so a refit after this change lands in the same cache
key with low-bit-different banks (GEMM shapes changed — force_refit once if banks must
be bit-stable across the change); and `latency_ms` divides by batch size, so latencies
from the new constants are not comparable to previous nights' (scoring.py docstring).
The remaining spec levers (bf16/TF32/compile, GPU smoothing + pooling, precomputed bank
norms) still need the recipe-keyed numeric policy before implementation.

**2026-12-01 — second pass, caps raised further (24 @ 1024-equivalent):** the first
raise (12 @ 1024-equiv) left the thin designs at ~4-6 GiB of an 11.6 GiB card.
FORWARD_ACT_UNITS 12 → 24 × 1024² and `temp_budget` back to 2^28 (the k-NN GEMMs were
already bandwidth-saturated at 2^28 — the GiB buys more in the batch, which is the
throughput lever). FORWARD_FEATURE_BYTES stays 3.9 GiB: it is what bounds the
pass-1 stream-cache stage (fp32 batch + up to 4 fp16 copies ≈ 2.5x its bytes — the
same envelope the L123@1696 corner already runs at night) and the scoring phase
(2x features + k-NN block). Measured design points now: 125 @ 448, 36 @ 768, 24/20
@ 1024 (L23/L12), 9 @ 1696 for the layer2-first designs (3x the original 8 @ 1024
batch), L123 unchanged at 8/3. Idle-GPU probe: c5 5.78 GiB, c4g1024 5.80 GiB,
c4g1696 5.94 GiB worst (activation extrapolation confirmed within ~1%); the c6@36
and L123 rows probe-measured 8.87/9.08 GiB the pass before (temp_budget reversion
only lowers them). Suite 372 passed (2 pre-existing night PLAN-drift failures).
Same caveats as the first raise: batch is not a recipe key (one force_refit if banks
must be bit-stable across the change) and latency_ms is not comparable across the
batch change.
