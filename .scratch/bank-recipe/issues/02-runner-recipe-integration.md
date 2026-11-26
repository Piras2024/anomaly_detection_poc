# 02: Runner derives key, meta and config from the recipe

**What to build:** The runner builds the bank recipe once per run — from the design entry, the
study constants and the resolved crop rectangle — and passes that same value to the cache path,
the fit and the load, so meta and cache key can never disagree. The bank cache path is hashed
from condition, name, the sorted training file list and the recipe; the previous
hand-maintained field list is deleted. Both fit paths (global loader and tiled pool) produce
the same meta shape: recipe keys plus the post-fit derived counters (pool patches, bank
patches). The run's config file records the recipe. The temporary legacy expected-meta
parameter on load and the recipe-less fit fallback are removed — no validation hole lingers.
Pre-recipe bank files are deleted once; the next GPU run refits under the new identity.

**Blocked by:** 01 (bank-recipe identity seam).

**Status:** resolved

- [x] Runner builds the recipe once per run from the design-entry cfg + study constants +
      resolved crop rect (resolved side from the condition's fixed rect when crop is on and
      the rect mode is fixed; `None` when crop is off or content-mode) and reuses that ONE
      value for bank_path, fit and load
- [x] `bank_path(banks_dir, condition, name, train_rel_paths, recipe)`: sha256 over condition,
      name, sorted training file list, recipe; short 8-hex suffix preserved; the old
      config/backbone/ratio/pool-caps field list is gone
- [x] Both fit paths (global `MemoryBank.fit` and the runner's tiled pool) write the same meta
      shape: full recipe + pool_patches + bank_patches
- [x] Run config.json records the recipe (so an audit shows the full bank identity)
- [x] Legacy `expected_meta` parameter removed from `load_bank`; recipe-less fit fallback
      removed; no reference to the old validation remains in docstrings (patchcore, runner)
- [x] The restore-verification script's bank-hash recomputation follows the new bank_path
      signature using the recipe recorded in each run's config.json
- [x] Existing pre-recipe bank files deleted from the MAIN checkout's bank cache dir
      (`/home/matteopiras/anomaly_detection_poc/poc_output/banks/` — untracked artifacts,
      invisible from the worktree); accepted one-time refit
- [x] Cache-path tests through the existing runner seam: deterministic for identical
      recipe + file list; a NEW key on any recipe-field change (sensitivity across all fields)
- [x] Full suite green via `just test`; final state matches the spec (no expected_meta
      anywhere; no legacy alias)
      → GREEN via the `test` recipe's exact command run directly (see Comments); 13 passed.

## Comments

- Context: spec `.scratch/bank-recipe/spec.md`; runner seams `runner.py`
  (`bank_path`, `run()`'s two fit/load branches, config.json writer); external caller
  `verify_restore.py:79` uses the old signature. Keep `run()`/`run_design()` public
  signatures unchanged (the notebook calls `runner.run_design` only).
- Resolved (implementer, ticket 02): runner builds ONE `bank_recipe` per run
  (design entry + PocConfig + resolved crop rect; `crop_side` from the condition's
  fixed rect when crop is on and the rect mode is fixed, else `None`; `rotation=False`
  and `tile_pad_px` recorded only for tiled entries; pool_seed=0) and reuses it for
  `bank_path`, both load branches, the global fit (`MemoryBank.fit(..., recipe=recipe)`)
  and the tiled fit (meta = `**recipe` + pool_patches + bank_patches, coreset ratio taken
  from the recipe, rng seeding unchanged). config.json now records `"recipe"` (keeps
  `pipeline_version`, read by verify_restore.py). patchcore: `fit` requires a keyword-only
  `recipe` (legacy ratio/extra_meta/seed params gone), `load_bank` lost `expected_meta`;
  docstrings state the final contract. verify_restore.py recomputes the hash from the
  recipe in each run's config.json; runs without a recipe (pre-recipe era) retire their
  bank like the version-mismatch case. Tests: `tests/test_bank_cache_path.py` (5 tests
  through `runner.bank_path` only: determinism, sorted train list, sensitivity across all
  16 RECIPE_KEYS + train list/condition/name); the two legacy-pinning tests in
  `tests/test_bank_recipe.py` updated to the required-recipe contract (incomplete-meta
  bank built by trimming a recipe fit's meta; new negative test pins that recipe-less fit
  and `expected_meta` load both raise TypeError). Deleted 7 pre-recipe bank files from
  poc_output/banks/ (`bank_forate_c1_*.pt` x2, c4 x2, c5 x2, c5r x1); dir now empty.
- Deviation (same as ticket 01): `just` crashes in this sandbox (DBus transient-scope),
  so the suite ran via the `test` recipe's exact command
  (`/home/matteopiras/miniconda3/envs/anomaly-poc/bin/python tests/mini_pytest.py tests`)
  — 13 passed, 0 failed; `python -m py_compile verify_restore.py` and
  `import runner, patchcore` clean. run()/run_design() signatures unchanged.
