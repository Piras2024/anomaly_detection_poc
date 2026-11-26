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

**Status:** ready-for-agent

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
