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

**Status:** claimed

- [ ] Variant fit → distinct bank path + content
- [ ] None-variant fit bit-identical end to end
- [ ] Augmented × variant composition order pinned
- [ ] Variant-bank scoring distinct through the seam
- [ ] Full suite green on CPU
