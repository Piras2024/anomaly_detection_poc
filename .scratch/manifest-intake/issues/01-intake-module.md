# 01: Intake module (load_manifest, split_rows, named fallback warning, synthetic-CSV seam tests)

**What to build:** A read-side intake module (`intake.py`) that owns the manifest-reading
ritual and the study's bucket selection, with one public pair:

- `load_manifest(root)` reads `{root}/poc_output/manifest.csv` with the
  sentinel-preserving flag (`keep_default_na=False`), re-parses the in-POC column into
  real booleans (a `"False"` string must never survive as a truthy), and validates that
  the required columns exist — a missing or renamed column raises at load, naming the
  missing columns. The required list is the manifest schema as written by dataset
  preparation: `filename, rel_path, orig_rel_path, condition, subset, defect, all_tags,
  tray, pos, area, res_code, scc, timestamp, qa_flags, in_poc, split`. The module owns
  this list — the two writers are frozen and keep their own copies by design.
- `split_rows(manifest, condition, crop_rects=None)` applies the study's bucket
  selection and returns a dict keyed by bucket with keys `train/val/test/gray`:
  training-good excluding frame-clipped images, validation-good, scraps, gray-zone
  (`split == "gray"`) — all restricted to the condition's in-POC rows. Transcribed, not
  redesigned: same rows in, same buckets out (the runner's four filter lines are the
  reference). Returned rows are copies, safe to mutate downstream.

Fallback crop with a named warning: when crop rects are passed, rows without a measured
rectangle (`crop_w` NaN) receive their condition's fixed rect (mode `"fixed"` only —
the exact transcription of the runner's defensive block); a dedicated warning category
lists the affected images by rel_path, per condition; an assert guarantees no NaN
`crop_w` remains in the crop-enabled path. With `crop_rects=None`, rows pass through
untouched (no fill, no warning, no assert).

Tests (`tests/test_manifest_intake.py`): a synthetic manifest CSV written to a temp
directory covers every bucket and both boolean encodings; assertions run against the
returned rows. CPU, no GPU, no dataset tree, one seam per test. Cases: `in_poc` returns
as real booleans; bucket membership matches the study's definitions exactly (including
the frame-clipped exclusion from training-good); a missing required column raises naming
it; the fallback fills an unmeasured row from the condition rect, the warning names that
image, and the assert holds; with no rects passed, rows pass through untouched.

**Blocked by:** None (can start immediately).

**Status:** resolved

- [x] `intake.py` with `load_manifest(root)`: sentinel-preserving read, `in_poc` re-parsed
      to real booleans, missing required columns raise at load naming them
- [x] `split_rows(manifest, condition, crop_rects=None)` → dict keyed
      `train/val/test/gray`, transcribed selection, returned rows are copies
- [x] Fallback: rects passed → unmeasured rows get the condition's fixed rect; warning
      (dedicated category) lists affected rel_paths per condition; assert: no NaN
      `crop_w` remains; `crop_rects=None` → untouched passthrough
- [x] `tests/test_manifest_intake.py`: synthetic CSV in a temp dir, both boolean
      encodings, all cases above, black-box through the two public functions only
- [x] Full suite green via the direct command (see Comments); red phase verified first

## Comments

- Context: spec `.scratch/manifest-intake/spec.md`; glossary `GLOSSARY.md` (**manifest**,
  **gray-zone** — the two entries this spec adds are already written on the integration
  branch). Prior art for test style: `tests/test_bank_recipe.py` and
  `tests/test_scoring_seam.py` (synthetic inputs, one seam per test, mini_pytest import
  shim). The ritual being replaced lives in `runner.py` (four filter lines + defensive
  fallback block in the global branch), `verify_restore.py` (lines ~31–32) and both
  notebooks' setup cells — read `runner.py` for the transcription reference.
- Writers stay frozen: `prepare_dataset.py` and `restore_manifest.py` are NOT touched,
  and the required-column list is NOT shared with them.
- Runtime: conda env `anomaly-poc`; suite runs via
  `/home/matteopiras/miniconda3/envs/anomaly-poc/bin/python tests/mini_pytest.py tests`
  (`just` crashes in this sandbox — DBus transient-scope; no network — pytest is not
  pip-installable). Tests are written in canonical pytest style and collected by
  `tests/mini_pytest.py`.
- Resolution (2026-11-26, mi/01-intake-module): built exactly the checkboxes.
  `intake.py` (worktree root, flat module): `REQUIRED_COLUMNS` owned by the module
  (writers untouched); `load_manifest` = `keep_default_na=False` read +
  `in_poc.astype(str).str.lower() == "true"` re-parse + `ValueError` naming all missing
  columns; `split_rows` = verbatim transcription of runner.py:221–225 (dict keyed
  train/val/test/gray, `.copy()` per bucket) with the fallback block from
  runner.py:296–304 (fill x/y/w only when rect exists and mode=="fixed", then
  `assert not df.crop_w.isna().any()` per bucket, same message); `crop_rects=None` →
  untouched passthrough (no fill/warning/assert). Warning: `FallbackCropWarning(UserWarning)`,
  one per call, message `condition '<cond>': N image(s) scored on the condition-fixed
  fallback crop: <rel_paths>` (deduped, stable order). Tests:
  `tests/test_manifest_intake.py`, 6 tests over a synthetic CSV in a temp dir
  (both "True"/"False" encodings on disk, all four buckets, frame-clipped exclusion,
  cross-condition + QA-excluded non-leak, missing-column raise, fallback fill + warning
  + assert, None-rects passthrough, copy-safety), black-box through the two public
  functions. Suite: baseline 36 passed / 0 failed; red phase verified with intake.py
  absent (all 6 new tests unreachable, `ModuleNotFoundError: No module named 'intake'`,
  exit 1); final 42 passed / 0 failed, exit 0; `import runner, intake` clean via the
  conda python. Deviation (fixture-level only, no API change): the test fixture
  reproduces the framing-augmented dtype shape (frame_clipped → bool, crop columns →
  float/NaN via to_numeric) after load_manifest, because `split_rows`' documented input
  is framing.ensure's output and `keep_default_na=False` alone leaves empty crop cells
  as `""` strings (never NaN) — verified empirically; intake's own contract is unchanged.
