# 01: view seam — pure fit-time augmentation function (geo, geo_photo)

**What to build:** one pure module-level function beside the prep-time rule's
owner (`preprocessing.py`, next to `load_frame`): `(prepared grayscale array,
policy, derived seed) → augmented grayscale array`. It composes *after* the full
prep-time rule (decode, crop, resize; rotation off), never sees loaders,
extractors, tiles or the dataset tree, and has no state. Spec:
`.scratch/bank-augmentation/spec.md` (Implementation Decisions → "One new seam:
the view function", "View policy (geo)", "View policy (geo_photo)", "Epoch
stream"). Codebase map with exact line pointers:
`/tmp/kilo/bank-aug-notes/codebase-map.md` §3.

- Policy `"geo"`: rotation drawn uniform over the full 0–360° circle; flip drawn
  uniform over {none, horizontal, vertical}; out-of-frame areas filled with the
  image's own background median — mirror the fill convention
  `framing.load_aligned` established (framing.py:267-272: subsample, pixels
  outside the inscribed circle, median, fallback 0) — never black borders.
- Policy `"geo_photo"`: same geometric draws plus, per view: brightness ±10 %,
  contrast ±10 %, gamma uniform in [0.8, 1.25], Gaussian noise σ ≤ 2 % of the
  8-bit range, blur σ ≤ 1 px. These ranges are study constants recorded in the
  spec and nowhere else; carry them as named module constants beside the
  function (the recipe carries the policy name, not the ranges).
- Shape and dtype of the output equal the input's (prepared square grayscale
  array, `load_frame`'s return type).
- Also provide the pure seed-derivation helper the fit wiring will use:
  `(aug_seed, image_index, epoch) → derived seed`, deterministic — same inputs,
  same derived seed; different (index, epoch) draws differ.
- Unknown policy name → loud `ValueError`.

Tests: CPU-only, tiny synthetic arrays, property and example tests on the seams
above — shape/dtype preserved; fill value equals the computed background median
for a synthetic image with known background (never 0 for a nonzero background);
identical inputs + derived seed → bit-identical output; geo_photo output stays
in the valid range and differs from input; policy dispatch; seed-derivation
determinism. Prior art: `tests/test_preprocessing.py` (style, mini_pytest
fallback import, plain functions, no fixtures). Runner:
`/home/matteopiras/miniconda3/envs/anomaly-poc/bin/python tests/mini_pytest.py tests`.

**Blocked by:** None (can start immediately).

**Status:** resolved

- [x] Pure view function + seed-derivation helper live in `preprocessing.py`
      beside `load_frame`; no loaders/extractors/tiles/dataset-tree awareness
- [x] geo: full-circle rotation, uniform 3-way flip, background-median fill
- [x] geo_photo: geo + the five photometric draws at the spec's fixed ranges as
      named module constants
- [x] Deterministic: same (array, policy, derived seed) → bit-identical output
- [x] CPU-only test suite passes (new suite beside test_preprocessing.py, plus
      the full existing suite)

## Answer

`preprocessing.py` gained `view_seed(aug_seed, image_index, epoch)` and
`augment_view(arr, policy, seed)` beside `load_frame`, with the spec's
photometric ranges as named module constants (`VIEW_BRIGHTNESS/CONTRAST/GAMMA/
NOISE_SIGMA/BLUR_SIGMA`) and a fixed documented draw order (rotation → flip →
brightness → contrast → gamma → noise-σ → blur-σ) guaranteeing bit-identical
refits. The background-median fill mirrors `framing.load_aligned` (later
extracted into the shared `framing.background_median_fill` by the review-fix
pass). `augment_view` dispatches only "geo"/"geo_photo" ("none" is rejected —
epoch-1/none fits never call the seam). Tests: `tests/test_view_seam.py`
(9 tests). Commits `bf65b64`…`54da6cf` on `ba/01-view-seam`; merged as
`1eb1b96` into `bank-augmentation`; suite 197 passed at the merge, 270 passed
at the branch tip after the review-fix merge (`a955ec5`). Deviation: the fill
circle is recentered on the prepared array (the framing precedent operates on
the full frame) — same convention, adapted coordinates.
