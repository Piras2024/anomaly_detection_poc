# 01: sequential builder seam — paper-literal streaming coreset

**What to build:** the new module-level seam beside the greedy coreset: a builder
that consumes an iterable of per-batch patch-feature tensors (the converged
boundary of both fit paths) plus the bank recipe and a device, and returns the
bank tensor and the finalized meta (the recipe as given plus the post-fit
counters). It never sees loaders, extractors, tiles or the dataset tree — its
only knowledge of the recipe is the `coreset_size` / `coreset_epochs` keys its
tests fabricate by hand. Algorithm is paper-literal (arXiv 2501.09579 §IV):
fill phase appends incoming patches in stream order until the coreset reaches
`coreset_size`; replace phase maintains a dense fp32 pairwise-distance matrix of
the coreset on the compute device (built once at fill), computes each incoming
patch's nearest-neighbor distance with the existing chunked k-NN helper, and
replaces when that distance strictly exceeds the coreset's minimum pairwise
distance (fp32, no epsilon), targeting the lower-index member of the argmin
pair; the replaced point's row/column is recomputed with one GEMV and the
matrix rescanned for the new argmin pair. Epochs: repeat passes until an epoch
makes zero replacements, capped at `coreset_epochs`. Edge: fewer total patches
than `coreset_size` — the coreset is all patches and the replace phase never
runs. The dense matrix capacity bound is accepted as-is: no fp16, no lazy
recomputation, no approximate-NN structure. The seam shape leaves room for
coreset melding later (merging banks from different runs) without revisiting
the builder.

**Blocked by:** None (can start immediately).

**Status:** resolved

- [ ] Builder consumes an iterable of per-batch patch-feature tensors plus the
      recipe and a device; returns the bank tensor and the finalized meta; no
      loader/extractor/tile/dataset awareness anywhere in the module
- [ ] Fill phase: patches appended in stream order until `coreset_size`
- [ ] Replace rule exactly as published: strict fp32 comparison against the
      coreset's minimum pairwise distance, replacement targets the lower-index
      member of the argmin pair, row/column recomputed with one GEMV, matrix
      rescanned for the new argmin pair
- [ ] Epochs repeat until an epoch makes zero replacements, hard-capped at
      `coreset_epochs`
- [ ] Stream smaller than `coreset_size`: coreset is all patches, replace phase
      never runs, no crash
- [ ] Finalized meta carries the four counters: final bank size
      (≤ `coreset_size`), total patches seen, replacements made, epochs run —
      deliberately not reusing the FPS pool-counter names
- [ ] CPU-only black-box tests with tiny crafted feature streams exercising
      the oracle arithmetic independently of the code: fill-only behavior; a
      distinctive patch must replace a member of the coreset's closest pair and
      a near-duplicate patch must not; replacement updates reflected in
      subsequent decisions; early stopping after a zero-replacement epoch;
      epoch cap honored; counter values match a hand-computed trace

## Answer

Landed `sequential_coreset(batches, recipe, device=None)` beside the greedy
coreset in `patchcore.py` (commit ad2217d): paper-literal fill-then-replace
streaming coreset — dense fp32 pairwise matrix built once at fill, strict
closest-pair replacement targeting the lower-index argmin member with one-GEMV
row/column recompute via the existing `_sq_dist_to_point` helper, patch
nearest-neighbor distances via the existing `chunked_cdist_min`, multi-pass
until a zero-replacement epoch capped at `coreset_epochs`, and the
`bank_patches` / `patches_seen` / `replacements` / `epochs_run` counters in the
finalized meta. Tests in `tests/test_sequential_coreset.py` (10 CPU-only
black-box tests on hand-traced 1-D streams) cover every checklist item; full
suite 31 passed, 0 failed.
