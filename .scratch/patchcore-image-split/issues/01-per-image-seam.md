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

**Status:** ready-for-agent

- [ ] `intake.resplit_good_per_image(manifest, condition, seed, val_frac)` — pure, per-image, seed-deterministic, order-independent
- [ ] Loud asserts: row count, pinned good counts, only-good-changed, val-good floor
- [ ] `tests/test_resplit_good_per_image.py` covers all spec cases black-box through `split_rows`
- [ ] Full suite green on CPU
