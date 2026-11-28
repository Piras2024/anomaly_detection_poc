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

**Status:** resolved

- [x] FPS branch, `finalize_pool`, `greedy_coreset`, `pool_cap`, FPS-only keys
      and constants removed; fit path sequential-only
- [x] Tiled design entries fail loudly (`NotImplementedError`) before any run
      dir; tiled scoring code preserved
- [x] Night fps arms, bench script, mode-dispatch tests removed; summary key
      tuples updated
- [x] Two schema pins updated; full test suite passes; `runs_archive/` untouched

## Answer

FPS retired outright: `patchcore.py` lost the fit fallback branch,
`finalize_pool`, `greedy_coreset`, `pool_cap`, `default_pool_max` and the
`CORESET_MODE`/`POOL_MAX_*` constants; recipe 20 → 14 keys; `_row_sq_norms`/
`_sq_dist_to_point` kept (`_SeqState` still uses them). Tiled fit fate: the fit
branch is removed and ALL tiling design entries fail
`NotImplementedError` via `check_fit_support` before any run dir (step-1
precedent); tiled scoring in `scoring.py` preserved. Retired keys on load: a
saved meta carrying them loads fine (completeness check requires
`RECIPE_KEYS ⊆ meta` and compares only `RECIPE_KEYS`) — archives untouched; a
configuration "asking for FPS" failed only incidentally (TypeError on removed
kwargs) until the review-fix pass added explicit `RETIRED_FPS_KEYS` rejection
naming the key (story 16). `rerun_tail_maps.py` updated mechanically (it set
the removed PocConfig fields). `bench_sequential_coreset.py` deleted per spec —
its `verify()` builder-vs-reference equivalence diagnostic is gone with it.
Night fps arms ("A fps", "D fps tiling") removed; summary tuples updated.
Commits `492d8f0` on `ba/03-fps-retirement`; merged as `8336860`; suite
270 passed at the branch tip.
