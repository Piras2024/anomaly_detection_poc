# 03: Merged Manifest builder (pure function, loud asserts)

**What to build:** As a POC operator, I want a pure DataFrame-in/DataFrame-out builder
in the module that owns the Manifest and bucket selection, that takes the
framing-augmented manifest and returns a pseudo-condition manifest: the in-POC rows of
both conditions copied with condition `merged` and rewritten split fields — no file
moved, nothing written to disk. Val-good comes from explicit tray names (seed-
independent, documented): forate = AR230524155335 + AR230505145703 (263 good);
non_forate = AR230524155335, AR230613095134, AR231025104259, AR231025122859 +
AR230524153008 (397 good). All other good go to train with frame-clipped excluded
(prep-time rule unchanged). Scraps are split per-image 50/50 between val and test,
stratified by condition × defect tag with seed 42 and deterministic sampling
(groupby + sample with a fixed random state); defect tags keep driving the
stratification only. Borderline stays in the gray bucket. The builder asserts the
expected bucket counts loudly so a routing mistake cannot pass silently.

**Blocked by:** 01 (bucket-count verification flows through the extended selection).

**Status:** resolved

- [x] Expected counts asserted in the builder (train-good 989, val-good 660 = 263+397,
      val-anomaly 151, test 151, gray 41 — scraps total 302 split 50/50)
- [x] Deterministic at seed 42: same manifest in, same rows out, every time
- [x] No-tray-straddle invariant among good: no tray appears in both train and val
- [x] Val-good exactly the five (distinct) explicit tray names; all other good in train;
      frame-clipped good never in train
- [x] Scrap stratification proportional per condition × defect tag (bave/ammaccatura/
      graffio/untagged each ~50/50 within rounding), condition × tag preserved
- [x] Anomalies straddling val/test are fine (bank never sees scraps); good never straddle
- [x] Crop/framing columns copied through unchanged (merged rows score with their
      source condition's measured crop)
- [x] Tests on synthetic framing-augmented manifests (same style as the intake tests):
      counts, determinism, invariants; full suite green via `just test`

## Answer

**Signature** (intake.py, after `split_rows` — the module that owns Manifest and
bucket selection):

    build_merged_manifest(manifest, seed=42) -> DataFrame

Input: the framing-augmented manifest (load_manifest + framing.ensure dtypes:
in_poc/frame_clipped real booleans). Output: a fresh DataFrame, condition rewritten
to `merged` on every in-POC row of the two studies (per-condition `isin` filter),
columns and crop/framing values copied through unchanged, index reset. Pure: the
input is never mutated; nothing touches disk.

**Split conventions**

- Val-good: explicit per-condition tray lists in `MERGED_VAL_TRAYS` — forate
  (AR230524155335, AR230505145703), non_forate (AR230524155335, AR230613095134,
  AR231025104259, AR231025122859, AR230524153008); the shared tray name is selected
  per source condition. A val tray goes to val whole; every other good is marked
  `split=train`, and the unchanged prep-time rule (split_rows) keeps frame-clipped
  rows out of the training bucket.
- Scraps 50/50: per source condition × defect group, `groupby(["condition",
  "defect"], sort=True)` + `group.sample(n=n_val, random_state=seed)`. Odd-sized
  groups alternate ceil/floor val shares in that sorted order (first odd group gets
  the extra image in val), so each group's val share stays within half an image of a
  true 50/50 — and on the real group sizes (91/59/27/100/18/6/1) the pooled split
  lands exactly on 151/151: val gets 30+45+14+9+0+3+50.
- Borderline (subset dubbio): split mark untouched → gray bucket.

**How the counts are asserted** — two loud asserts inside the builder: (1) val-good
per source condition against `MERGED_VAL_GOOD` (263/397, naming the explicit
trays); (2) the `MERGED_EXPECTED_COUNTS` bucket counts — train_good 989, val_good
660, val_anomaly 151, test_anomaly 151, gray 41 — evaluated by running
`split_rows(merged, "merged")`, i.e. the very selection the notebook will score
with, so a routing mistake in either the builder or the selection (or a drifted
dataset) fails at build time naming observed vs expected.

**Tests** — tests/test_merged_builder.py, 9 black-box tests on a synthetic
spec-shaped replica (exact real group sizes; one frame-clipped good per condition
beyond the 989; source condition encoded in rel_path since files are never moved):
copy/purity, per-tray val-good routing, exact per-group stratification (hand-derived
literals + within-half rule), gray untouched, spec bucket counts through split_rows
with clipped rows in no bucket, off-spec manifest trips the loud assert (observed
count named), determinism at seed 42 (default == seed 42; seed 7 redraws, same
counts), no-tray-straddle among good while scraps straddle, framing columns/
outsider-row passthrough. Full suite via `just test`: 133 passed, 0 failed.
