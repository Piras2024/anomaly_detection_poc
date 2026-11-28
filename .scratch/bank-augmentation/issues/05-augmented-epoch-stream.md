# 05: augmented epoch stream — fit-only view composition in the sequential path

**What to build:** compose the view seam into the fit path so a `geo`/`geo_photo`
recipe streams epoch 1 as the clean prepared originals and epochs 2+ as one
fresh random view per image per epoch, in manifest order, feeding the existing
sequential builder seam unchanged. Spec: `.scratch/bank-augmentation/spec.md`
(Implementation Decisions → "Epoch stream", "One new seam"; user stories 4, 5,
8, 31; Out of Scope → "Tiled fits"). Codebase map:
`/tmp/kilo/bank-aug-notes/codebase-map.md` §1, §3.

- Composition point: the prepared grayscale array exists in
  `PocImageDataset.__getitem__` (patchcore.py:82-87) before normalization —
  the only composition point. The same dataset class serves the scoring loader
  (`poc_image_loader` is used by both fit and `scoring._score_rows_global`), so
  augmentation must be **fit-only**: a loader/dataset configured for a fit
  stream augments; the scoring path must provably never see a view. Design is
  yours (flag/epoch-aware dataset vs an epoch-aware wrapping stream), with two
  hard constraints: the sequential builder seam
  (`sequential_coreset(batches, recipe, device)`) is unchanged, and `_FeatureStream`'s
  re-iteration + VRAM discipline pattern is respected.
- Epoch semantics: epoch 1 clean originals; epochs 2+ one fresh view per image
  per epoch; the per-(image, epoch) draws derive deterministically from the
  recipe's `aug_seed` via the ticket-01 seed-derivation helper (image index =
  manifest order). Bit-identical refits from the same inputs and recipe (the
  cuDNN deterministic pin path already exists — keep it).
- Loud failure: an augmented tiled experiment fails with
  `NotImplementedError` before any run dir exists, mirroring the sequential
  step-1 precedent (runner.py:102-112 pattern) — extend the runner's
  tiling validation for `augmentation != "none"`.
- Forward count per fit unchanged: same epochs, same stream size. Early-stop
  behavior is untouched (an augmented bank's "5 epochs" stays a cap;
  `epochs_run`/`patches_seen` in meta record reality).

Tests: CPU-only, fake extractor + synthetic loader (prior art:
`tests/test_sequential_coreset.py`, `tests/test_fit_dispatch.py`,
`tests/seam_testkit.BlockMeanExtractor`). Assert externally observable
behavior only: the epoch-1 invariant end-to-end through `MemoryBank.fit` —
`augmentation="geo"` (or geo_photo) at epochs=1 is bit-identical to
`augmentation="none"`; bit-identical across refits from the same inputs and
recipe; a different `aug_seed` changes the bank (seed is load-bearing); bank
≤ coreset size; scoring path unaffected (records equal with/without the
machinery present); augmented+tiled raises before any run dir.
Runner: `/home/matteopiras/miniconda3/envs/anomaly-poc/bin/python tests/mini_pytest.py tests`.

**Blocked by:** 01, 04.

**Status:** ready-for-agent

- [ ] Epoch 1 clean, epochs 2+ one fresh view per image, manifest order; draws
      deterministic from `aug_seed` per (image, epoch)
- [ ] Builder seam unchanged; scoring path provably augmentation-free
- [ ] Epoch-1 invariant (augmented epochs=1 ≡ none) bit-identical end-to-end;
      different seed → different bank; refits bit-identical
- [ ] Augmented tiled fails loudly before any run dir; full suite passes
