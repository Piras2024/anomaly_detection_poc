# 01: per-image split seam — `resplit_good_per_image` + tests

**What to build:** the twin experiment's single new seam, as a pure CPU-only
function in `intake.py` plus its black-box test file. As a maintainer of the
split machinery I can draw one condition's good in-POC train/val split
**per image** instead of per tray: `intake.resplit_good_per_image(manifest,
condition, seed, val_frac)` — the per-image twin of `resplit_good_by_tray`
(spec Implementation Decisions "Seam"). One seeded draw, no tray constraint:
a seeded permutation of the condition's good rows, the first
`round(n_good * val_frac)` to val, the rest to train — images of the same
tray may straddle train and val (the broken invariant is the feature).
Frame-clipped good participate in the count and the draw exactly as prep
counted them (`split_rows` re-excludes them from train at read time, that
exclusion stays intact downstream). Scrap is never moved to val; gray,
excluded rows and every column pass through untouched.

The draw must be independent of the input manifest's row order (sort the
good rows by a stable key — rel_path — before shuffling). Purely
deterministic from (rows, seed, val_frac): no I/O, no globals, the input
manifest never mutated; returns a full manifest COPY with the `split` column
rewritten ONLY on the condition's in-POC good rows currently in
(train, val).

Loud asserts in the merged-builder style (same discipline as
`resplit_good_by_tray`): row count preserved (nothing created, nothing
lost), per-condition good count pinned at `RESPLIT_GOOD_COUNTS`, no split
value changed outside the condition's good rows, and the guard — val-good
must reach `RESPLIT_MIN_VAL_GOOD` or the function raises (below it the 5%
Operating threshold quantile degenerates).

Tests: new `tests/test_resplit_good_per_image.py`, the direct twin of
`tests/test_split_resplit.py` (same fixture style, same black-box discipline
— synthetic framing-augmented DataFrames verified through
`intake.split_rows`, no files, no GPU, no internals inspected). Cases:
determinism (same seed → same split; input untouched; a copy), per-image
unit (rows of the same tray on opposite sides), size conservation (at the
on-disk ratio val_frac = 213/686 the split marks land exactly 473 train /
213 val), no scrap in val, gray and excluded untouched, row and column
count conserved, only the condition's good rows changed, guard violation
raises loudly naming observed and minimum, order independence (shuffled
input rows → identical assignment by rel_path).

Frozen by spec: `prepare_dataset.py`, `runner.py`, `evaluation.py`,
`patchcore.py`, `scoring.py`, `pixel_baseline.py` — do not touch them; the
write side stays frozen. If you find a production bug, stop and report it
instead of patching around it.

Context: spec `.scratch/patchcore-image-split/spec.md` (Implementation
Decisions "Seam", Testing Decisions); prior art `intake.py`
(`resplit_good_by_tray`, `RESPLIT_GOOD_COUNTS`, `RESPLIT_MIN_VAL_GOOD`,
`split_rows`), `tests/test_split_resplit.py` (the direct twin — copy its
fixture shape), `tests/test_merged_builder.py` (loud-assert style). Notebook
cell dumps for later tickets: `/tmp/kilo/patchcore-image-split/cell_*.md|py`.

Full suite green via
`/home/matteopiras/miniconda3/envs/anomaly-poc/bin/python tests/mini_pytest.py tests`.

**Blocked by:** None (can start immediately).

**Status:** resolved

- [x] `intake.resplit_good_per_image(manifest, condition, seed, val_frac)` — pure, per-image, seed-deterministic, order-independent
- [x] Loud asserts: row count, pinned good counts, only-good-changed, val-good floor
- [x] `tests/test_resplit_good_per_image.py` covers all spec cases black-box through `split_rows`
- [x] Full suite green on CPU

## Answer

Landed on `pcis/01-per-image-seam` (based on `patchcore-image-split` @ 867d374;
merge of the integration tip before resolution: "Already up to date").

- `intake.py`: `resplit_good_per_image(manifest, condition, seed, val_frac)` after
  `distinct_resplits` — the per-image twin of `resplit_good_by_tray`. Drawable pool =
  the condition's in-POC good rows currently marked train/val (on the real manifest,
  all of them), sorted by rel_path (stable) before one `random.Random(seed)` shuffle;
  first `round(n_good * val_frac)` to val, rest to train; frame-clipped good counted
  and drawn like prep counted them. Pure copy, no I/O, input never mutated. Loud
  asserts in the by_tray register: row count, per-condition good count pinned at
  `RESPLIT_GOOD_COUNTS`, every non-good split value identical, and the val-good
  guard at `RESPLIT_MIN_VAL_GOOD`. Module docstring gained the twin sentence.
- `tests/test_resplit_good_per_image.py`: 10 black-box tests through `intake.split_rows`,
  fixture copied from `tests/test_split_resplit.py` (same replica at the pinned counts):
  determinism/purity/copy, per-image unit (a tray straddles, in marks and in buckets),
  size conservation at `val_frac = 213/686` (exactly 473 train / 213 val marks, seeds 1 and 42),
  no scrap in val, gray+excluded rows byte-identical on every column, row/column
  conservation + only-the-condition's-good changed, frame-clipped good ride the draw and
  never reach training, guard raises naming observed and minimum, off-spec count trips the
  pin (687 named, per-condition), order independence (shuffled input rows → identical
  assignment by rel_path).
- Guard message, exact: `per-image resplit val-good for {condition}: observed {n}, minimum
  50 — below it the 5% quantile degenerates`.
- Suite: `/home/matteopiras/miniconda3/envs/anomaly-poc/bin/python tests/mini_pytest.py tests`
  → **346 passed, 2 failed**; the 2 failures (`test_night_block_filter.py
  ::test_g_block_sits_after_e_and_is_the_last_static_block`,
  `test_night_merged_sweep.py::test_merged_plan_is_a_small_frozen_knob_sweep`) were
  reproduced on the clean base commit 867d374 before any edit — pre-existing, unrelated
  to intake. New file: 10 passed, 0 failed. TDD: red first (10 × AttributeError), then
  green on the first implementation run.

Commits: `f60cb0b` "per-image split seam: resplit_good_per_image + tests (ticket 01)";
resolution commit follows this one.

## Comments

Two-axis code review of the integration diff, dispositions (branch
`pcis/05-review-fixes`):

1. _Avoid_ drift — the phrase "per-image resplit" survived in prose against
   the Image draw entry's _Avoid_ list. Fixed: the `resplit_good_per_image`
   docstring now leads with the glossary term ("The image draw (the twin
   experiment's per-image seam) …"), all four loud-assert messages moved to
   the "image draw …" register, and the tests' module docstring + two
   assert-help strings reworded. The greppable numbers stay loud (observed +
   minimum 50); the seam identifier is glossary-sanctioned and unchanged. The
   "Guard message, exact" line in the Answer above records the message as
   landed then — left as history; the current guard reads `image draw
   val-good for {condition}: observed {n}, minimum 50 — below it the 5%
   quantile degenerates`.
2. Untouched-assert strengthening — fixed: the asserted-untouched mask is now
   `~drawable`, i.e. every row the seam did not redraw is asserted
   byte-identical, closing the gap where a condition good in-POC row arriving
   outside (train, val) (unreachable on the real manifest) was neither
   redrawn nor asserted. New test
   `test_in_poc_good_outside_train_val_passes_through_undrawn`: an in-POC
   good row with split='excluded' passes through on every column and is not
   counted into the draw (54 val, not 55).
3. Extracting the four loud asserts into a helper shared with
   `resplit_good_by_tray` — declined. The spec mandates the loud asserts
   inline ("in stile merged-builder"), the documented pattern is asserts
   ending the function at each site, the two sites' message vocabularies
   intentionally differ, and a helper would hide the loudness for a
   2-call-site saving. Decision, not an omission — no code change.

Suite after 1+2: 347 passed, 2 failed (the two pre-existing night-plan
failures). Commit: "review fixes: image-draw _Avoid_ drift,
untouched-assert strengthening (code-review)".
