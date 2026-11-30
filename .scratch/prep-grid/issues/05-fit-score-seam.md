# 05: fit/score seam — end-to-end variant tests

**What to build:** the black-box end-to-end seam tests of spec Testing
Decisions "Fit/score seam" (new test file, no production code expected):

- With a fake extractor (`tests/seam_testkit.py` `BlockMeanExtractor`) and
  synthetic rows/trees: a **variant fit produces a bank distinct from the none
  fit** — different cache path (the recipe's `prep_variant` changes the hash)
  and different bank content.
- The **none-variant fit is bit-identical to the current fit** end to end —
  the identity invariant at the fit level; follow the refit-bit-identity
  pattern of `tests/test_augmented_epoch_stream.py` and
  `tests/test_fit_dispatch.py:68`.
- An **augmented-policy × variant combination composes in the documented
  order**: views are drawn on the variant-prepared originals (pin with a 2-D
  variant, e.g. flatfield, at augmentation "geo"; augmentation × prep arms are
  out of scope for the grid but the order is contract).
- Scoring through the seam: scored records for a variant bank are distinct
  from the none bank's on the same synthetic inputs (fake extractor,
  `scoring.DEVICE` pinned to CPU per `tests/test_scoring_seam.py:28`).

CPU-only, no dataset tree, no GPU; do not touch production modules — if you
find a production bug, stop and report it instead of patching around it.
Full suite green via
`/home/matteopiras/miniconda3/envs/anomaly-poc/bin/python tests/mini_pytest.py tests`.

Context: spec `.scratch/prep-grid/spec.md` (Testing Decisions "Fit/score
seam"); map `/tmp/kilo/prep-grid-notes/codebase-map.md` §3, §6; pitfalls
`/tmp/kilo/prep-grid-notes/pitfalls.md` §1, §8.

**Blocked by:** 03, 04.

**Status:** resolved

- [x] Variant fit → distinct bank path + content
- [x] None-variant fit bit-identical end to end
- [x] Augmented × variant composition order pinned
- [x] Variant-bank scoring distinct through the seam
- [x] Full suite green on CPU

## Answer

Landed `tests/test_prep_fit_score_seam.py` (new file, 5 tests): variant fit →
distinct bank path + content; none-variant fit bit-identical to the historical
call shape (drift-simulated negative control); epoch-stream order pinned
bit-exactly `load_frame(variant)` → `augment_view` → normalize; geo×flatfield
fit 3-way distinct — views over prepared originals; variant-bank scoring
distinct through `score_rows` with an independent block-feature oracle.
Merged as `1b5de18` into `prep-grid` (ticket branch tip `de9719f`); suite
334 passed / 2 failed — the 2 known pre-existing night-plan baseline failures
(test_night_block_filter, test_night_merged_sweep). Test-mechanics deviations
worth remembering: (a) FakePoc restated locally — importing `test_scoring_seam`
from a file sorting before `test_runner_artifacts` breaks that file's
ambient-device run on GPU boxes, so never import `test_scoring_seam` from
earlier-sorting modules and never pin `scoring.DEVICE` at module level;
(b) device pins scoped and restored per test; (c) `fit_bank` derives the loader
variant from `recipe["prep_variant"]` (test-kit structural mirror of runner
threading); (d) gradient-blob fixtures (the ramp is ~flatfield-invariant at
σ=60 on 16-px fixtures, the blob supplies surviving structure).
