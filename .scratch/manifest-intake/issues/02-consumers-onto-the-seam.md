# 02: Consumers onto the seam (runner, verify_restore, notebook setup cells)

**What to build:** Every reader of the manifest goes through the intake seam.

- **Runner:** the four bucket filter lines and the defensive fallback block in the
  global branch collapse into one `split_rows` call; the condition/in-POC sub-selection
  the rotation register reads stays. The crop=False clearing of the crop columns is cfg
  semantics, not intake's — it stays in the runner (pass `crop_rects=None` to
  `split_rows` when the design entry has `crop: False`, then clear the crop columns).
  With `split_rows` owning the fallback, the tiled branch inherits it: an unmeasured row
  now receives the condition-fixed crop in tiled mode too — the global/tiled divergence
  on unmeasured rows ends, with no other behavioral change (same rows in, same buckets
  out, same scores).
- **Verification script:** `verify_restore.py` loads through `load_manifest` and takes
  the training-good train list (the bank-hash input) from `split_rows` — the restore
  workflow validates the same intake path used by runs. Order matters: the split call
  must come after `framing.ensure` (it needs the framing columns).
- **Notebooks:** both setup cells (`run_experiments.ipynb`'s manifest-load cell and
  `baseline_med_diff.ipynb`'s load cell) replace the two-line read ritual with
  `load_manifest`. Edit the notebook JSON surgically — source lines only, cells and
  outputs otherwise untouched.
- **Frozen by design:** `prepare_dataset.py` and `restore_manifest.py` stay untouched;
  no compatibility shims anywhere.

**Blocked by:** 01 (intake module).

**Status:** resolved

- [ ] Runner: one `split_rows` call replaces the four filter lines; the defensive
      fallback block is deleted; crop=False clearing stays a runner concern; the tiled
      branch now gets the fallback (unmeasured rows cropped identically in both modes)
- [ ] `verify_restore.py` on the seam: `load_manifest` + `split_rows` for the train
      list, called after `framing.ensure`
- [ ] Both notebooks' setup cells load via `load_manifest`; notebook JSON stays valid
- [ ] Writers untouched: `prepare_dataset.py`, `restore_manifest.py` unchanged
- [ ] Full suite green via the direct command (see Comments), `import runner, intake`
      clean; runner-artifact tests pass unchanged (no behavioral change)

## Comments

- Context: spec `.scratch/manifest-intake/spec.md`; ticket 01's resolution (the seam
  contract); glossary `GLOSSARY.md`. Current code: `runner.py` (`run()` — the four
  filter lines and the global branch's defensive block are the transcription reference;
  the rotation register keeps its condition/in-POC sub-selection), `verify_restore.py`
  (the ritual + the training-good bank-hash list), both notebooks' setup cells.
- Runtime: conda env `anomaly-poc`; suite runs via
  `/home/matteopiras/miniconda3/envs/anomaly-poc/bin/python tests/mini_pytest.py tests`
  (`just` crashes in this sandbox — DBus transient-scope; no network — pytest is not
  pip-installable). Validate notebook JSON with
  `/home/matteopiras/miniconda3/envs/anomaly-poc/bin/python -c "import json;
  json.load(open(...))"` per edited notebook.
- The bank-cache key must not change: the train list (rel_paths) and recipe inputs are
  identical to today's — if the runner-artifact bank-path tests fail, the transcription
  drifted.
- Resolution (2026-11-26, mi/02-consumers-onto-the-seam): built exactly the checkboxes;
  refactor/migration, suite green throughout, no new tests (the ticket asks for none —
  the moved fallback is already pinned by ticket 01's intake tests).
  - `runner.py`: `run()` now calls `intake.split_rows(manifest, condition,
    crop_rects if cfg["crop"] else None)` once — `train_rows = buckets["train"]` feeds
    `bank_path` and both fit loops, and both score loops iterate the val/test/gray
    entries (`("val", "test", "gray")` → `buckets[bucket]`). The global branch's
    defensive fallback block (fill + assert) is deleted — split_rows owns it; the
    crop=False clearing of the crop columns stays in the runner (cfg semantics), over
    `buckets.values()` as before over the four frames. The tiled branch inherits the
    fallback through the seam: unmeasured rows now get the condition-fixed crop in
    tiled mode too (previously silently uncropped there), ending the global/tiled
    divergence. Rotation register's condition/in-POC `sub` selection, run() signature,
    recipe/bank logic, crop_side computation and all artifact formats unchanged.
    `import intake` added to the flat-module import group.
  - `verify_restore.py`: the two-line read ritual is now `intake.load_manifest(ROOT)`;
    the step-3 training-good bank-hash list is
    `sorted(intake.split_rows(man, cond)["train"].rel_path)` — called after
    `framing.ensure` (step 2), which supplies the framing columns. Prints/behavior
    otherwise unchanged.
  - `run_experiments.ipynb` (setup cell 5): ritual → `manifest = load_manifest(ROOT)`;
    `from intake import load_manifest` added to the cell's import block (matches the
    notebook's single-function from-import style, cf. `from framing import crop_of`).
  - `baseline_med_diff.ipynb` (load cell 0): ritual → `manifest =
    intake.load_manifest(ROOT)`; `import intake` added to the flat-module import group
    (`evaluation`, `framing`, `intake`, `runner`). Both notebooks edited surgically at
    the source-line level: verified cell count, structure and all other cells/outputs
    byte-identical to base (only the target cell's source changed).
  - FROZEN verified: `prepare_dataset.py`, `restore_manifest.py` byte-identical to
    base; no compatibility shims.
  - Suite: baseline 42 passed / 0 failed → after runner 42/0 → after verify_restore
    42/0 → final 42 passed / 0 failed, exit 0. `import runner, intake` clean via the
    conda python; both edited notebooks parse via `json.load` (nbformat 4.4 / 4.5).
    Bank-cache key unchanged: runner-artifact tests (incl. both bank-path tests) pass
    unchanged.
  - Deviations: none. One placement nuance, semantically identical to the deleted
    block: the crop=False clearing loops over `buckets.values()` (train, val, test,
    gray — same four frames, same order) instead of the deleted locals.
- Review fix (2026-11-26, mi/03-review-fixes): `split_rows`'s FallbackCropWarning now
  names only the unmeasured rows of the scored buckets (val/test/gray) — train rows are
  fit on, never scored — and says they "will be scored" on the condition-fixed fallback
  crop; fill and the NaN assert still cover every bucket, so the runner's `buckets[bucket]`
  scoring loops see identical rows and the same NaN-free guarantee.
