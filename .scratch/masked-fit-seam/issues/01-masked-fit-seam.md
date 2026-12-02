# 01: masked fit seam in `patchcore.py` (stream + `MemoryBank.fit` masked branch)

**What to build:** the masked fit mechanism the notebooks re-implement as
`MaskedPatchStream` + `fit_bank` plumbing, inside `patchcore.py` next to
`_FeatureStream`, so the `anelli` fit policy goes through the module's own seam:

- `patchcore.MaskedPatchStream` — public twin of `_FeatureStream`: re-iterable,
  per epoch loader → extractor → per-image selection of the mask-on patch rows
  (`feats[j][mask]`, concatenated `(n_masked, D)`); masks precalculated
  caller-side (one decode per image, reused across epochs);
  `patches_per_epoch` known at construction (StreamCache contract honored from
  batch one); nothing of a batch survives the yield (same `del` discipline).
- `MemoryBank.fit(..., patch_masks=None, fit_meta=None)` — with `patch_masks`
  (rel_path → boolean `(PATCH_GRID, PATCH_GRID)` mask, computed by the caller via
  `pixel_baseline.project_masks` + `region_variant_mask`), the sequential branch
  streams through `MaskedPatchStream` instead of `_FeatureStream`, with the same
  runner loader, recipe (`bank_recipe_for`), fp16 stream-cache policy and the
  module-internal deterministic cuDNN pin/restore (try/finally, exception-safe);
  `fit_meta` (caller vocabulary: mask kind, fractions, patch grid, fit tag) is
  merged into `bank.meta` without clobbering recipe keys; an incomplete coreset
  fill raises loudly naming observed vs wanted size (the notebook's fill assert
  moves into the module for both branches). Without `patch_masks`, today's full
  behavior is bit-for-bit unchanged.
- `patchcore.patch_stride(layers)` — 4 when `layer1` is present else 8, beside
  `forward_batch_size`; notebooks drop the inline ternary.

The policy knob (`CORESET_SIZES` tag → (policy, size)) stays notebook-side; no
`PocConfig`/`runner.run` changes, no bank files, empty-mask row filtering and
counting stays caller-side.

All six root notebooks delete their `MaskedPatchStream` and the `fit_bank`
internals (cuDNN try/finally, meta bookkeeping, fill assert) and call
`MemoryBank.fit(..., patch_masks=..., fit_meta=...)`; `fit_bank` shrinks to mask
construction + the module call.

Tests: new `tests/test_masked_patch_stream.py` — tiny synthetic loader/extractor
fixtures, toy masks, CPU-only; prior art `tests/test_sequential_coreset.py`,
`tests/test_runner_coreset_mode.py`, `tests/test_forward_batch.py`. Cases: stream
selection correctness (only masked rows, row/image order, `(n_masked, D)`
concatenation); re-iterability (two epochs → identical batches, same
`patches_per_epoch`, no cross-epoch leakage); masks precalculated (loader call
count via a fake loader); `patches_per_epoch` known before the first batch; fit
branch: masked `patches_seen` accounting, `fit_meta` merged without clobbering
recipe keys, incomplete fill raises with observed/wanted, cuDNN flags restored on
exception, full branch unchanged on existing fixtures; `patch_stride` for
`(layer2, layer3)` → 8 and with `layer1` → 4.

Frozen by spec: `sequential_coreset` (primitive, unchanged),
`_FeatureStream`, `StreamCache`, `save_bank`/`load_bank`, `bank_recipe`/
`bank_recipe_for`, `runner.py`, `pixel_baseline.py`, `scoring.py`, `evaluation.py`.

Context: spec `.scratch/masked-fit-seam/spec.md` (Implementation Decisions,
Testing Decisions); prior art `patchcore.py` (`_FeatureStream` contract,
`MemoryBank.fit` sequential branch, cuDNN pin), `tests/test_sequential_coreset.py`
(synthetic builder fixtures).

Full suite green via
`/home/matteopiras/miniconda3/envs/anomaly-poc/bin/python tests/mini_pytest.py tests`.

**Blocked by:** None (can start immediately).

**Status:** ready-for-agent

- [ ] `patchcore.MaskedPatchStream` public with the `_FeatureStream` contract; `MemoryBank.fit` masked branch (`patch_masks`, `fit_meta`, loud fill, module-internal cuDNN pin); `patchcore.patch_stride`
- [ ] `tests/test_masked_patch_stream.py` covers all spec cases, CPU-only black-box; full branch bit-for-bit unchanged on existing fixtures
- [ ] All six root notebooks import the seam; inline `MaskedPatchStream` and `fit_bank` plumbing deleted (policy knob and empty-mask filtering stay kernel-side)
- [ ] Full suite green on CPU
