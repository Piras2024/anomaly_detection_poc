# 03: FPS coreset retirement — fit path sequential-only

**What to build:** delete the FPS coreset mode outright so the fit path is
sequential-only. Spec: `.scratch/bank-augmentation/spec.md` (Solution;
Implementation Decisions → "FPS mode deleted outright"; user stories 15, 16).
Codebase map with exact line pointers:
`/tmp/kilo/bank-aug-notes/codebase-map.md` §1, §4, §5, §8.

- `patchcore.py`: remove the FPS fallback branch in `MemoryBank.fit`
  (:493-505), `finalize_pool`, `greedy_coreset`, `pool_cap`, the
  `CORESET_MODE`/`POOL_MAX_GPU`/`POOL_MAX_CPU` constants, the `pool_max`
  parameter of `MemoryBank.fit`, and any now-private helper whose only
  remaining consumer was deleted code (check `_row_sq_norms`/`_sq_dist_to_point`
  after removing the bench script). `sequential_coreset` and `_SeqState`
  (the |M|² fp32 capacity bound, already the accepted operating point) are
  untouched.
- Recipe keys: drop `coreset_mode`, `coreset_ratio`, `pool_seed`,
  `pool_max_gpu`, `pool_max_cpu`, `vram_fraction` from `RECIPE_KEYS` and the
  `bank_recipe` builder (20 → 14 keys). Historical `runs_archive/` recipes are
  never rewritten.
- `runner.py`: `PocConfig` loses the pool fields and `coreset_mode`;
  `CORESET_MODES` and `check_coreset_mode`'s mode validation go away. The tiled
  fit branch (runner.py:295-325, the other `finalize_pool` consumer) is removed
  with it — with FPS gone there is no tiled builder, so tiling design entries
  now fail loudly with `NotImplementedError` **before any run dir exists**,
  mirroring the sequential step-1 precedent (runner.py:102-112; asserted by
  tests that no run dir / banks dir is created). Tiled *scoring* code in
  `scoring.py` stays (not a fit path). Docstrings updated (runner.py:9).
- `night_run.py`: `BASE` drops the pool overrides; PLAN loses the fps arms
  ("A fps", "D fps tiling") and their labels/helpers; the night summary extra
  key tuple drops `coreset_mode`. `night_report.py` `POC_KEYS` likewise.
- Delete `bench_sequential_coreset.py` (spec orders it; its `verify()` was the
  builder-vs-reference equivalence diagnostic — note the loss in the report).
- Tests: remove/adjust the mode-dispatch tests — `test_fit_dispatch.py` FPS
  meta guards, `test_runner_coreset_mode.py` fps defaults/study-entry/
  unknown-mode tests become sequential defaults + tiled-loud-failure tests;
  update the two hard schema pins (`test_bank_recipe.py` `len(RECIPE_KEYS)`
  and the `CHANGED` dict in `test_bank_cache_path.py`). A recipe still asking
  for FPS: since `coreset_mode` is no longer a recipe key, a stored bank whose
  meta carries retired keys loads fine (archives untouched) — no silent
  fallback exists anymore because there is no dispatch; document this reading
  in the ticket report.

Note: the recipe will grow three new keys in ticket 04 (blocked by this one) —
do not add them here; this ticket only shrinks.

Runner: `/home/matteopiras/miniconda3/envs/anomaly-poc/bin/python tests/mini_pytest.py tests`.

**Blocked by:** None (can start immediately).

**Status:** ready-for-agent

- [ ] FPS branch, `finalize_pool`, `greedy_coreset`, `pool_cap`, FPS-only keys
      and constants removed; fit path sequential-only
- [ ] Tiled design entries fail loudly (`NotImplementedError`) before any run
      dir; tiled scoring code preserved
- [ ] Night fps arms, bench script, mode-dispatch tests removed; summary key
      tuples updated
- [ ] Two schema pins updated; full test suite passes; `runs_archive/` untouched
