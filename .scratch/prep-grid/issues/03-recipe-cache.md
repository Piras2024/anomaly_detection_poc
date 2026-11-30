# 03: recipe seam — PocConfig field, study-values check, recipe key, cache key

**What to build:** `prep_variant` joins the bank recipe next to `augmentation`
and `gray_split` (spec Implementation Decision "Recipe schema grows by one
key"):

- `runner.PocConfig` gains `prep_variant: str = "none"` (`runner.py:80-102`).
- `runner.check_study_values` gains the check `unknown prep_variant {v!r}
  (allowed: [...])` in the exact style of the augmentation/gray_split checks
  (`runner.py:125-144`), reading the allowed names from the preprocessing
  registry (single source — never a second name list). It already runs before
  any run dir exists.
- `patchcore.bank_recipe` gains a `prep_variant` kwarg (always a string, never
  null), added to `RECIPE_KEYS` (17 → 18) and to the built dict
  (`patchcore.py:342-409`); `runner.run` threads `poc.prep_variant` into the
  builder call (`runner.py:329-334`). Cache key changes automatically via
  `runner.bank_path` (`runner.py:173-181`) — no change there.
- Load-time comparison: the existing field-by-field diff already names a
  drifted `prep_variant`; no code change expected — pin it in tests.
- The schema change invalidates every cached bank exactly once (spec-accepted):
  old bank metas lack the key and fail the completeness check naming it — do
  not make the missing-key check lenient for `prep_variant`
  (pitfalls §5).
- Do not touch `night_run.py` here (the grid ticket owns its summary extras).

Tests: update the two hard pins — `tests/test_bank_recipe.py:69`
(`len(RECIPE_KEYS) == 18`) and `tests/test_bank_cache_path.py` (`CHANGED`
gains a `prep_variant` override that changes the hash, `set(CHANGED) ==
RECIPE_KEYS` holds). New cases per spec Testing Decisions "Recipe seam":
`prep_variant` round-trips in the recipe; a load with a drifted variant names
the field (`prep_variant: got ..., expected ...` + refit remedy, mirroring
`tests/test_bank_recipe.py:158-175`); two variants of the same inputs produce
different cache paths; the default "none" key coexists with pre-spec banks'
behavior (none-behavior identical, new banks keyed apart). Add the
`prep_variant == "none"` default pin and an unknown-variant-rejected-before-
run-dir case to `tests/test_runner_coreset_mode.py` (patterns at `:43-53`,
`:139-167`). Full suite green on CPU via
`/home/matteopiras/miniconda3/envs/anomaly-poc/bin/python tests/mini_pytest.py tests`.

Context: spec `.scratch/prep-grid/spec.md` (stories 9-12, Implementation
Decision "Recipe schema grows by one key", Testing Decisions "Recipe seam");
map `/tmp/kilo/prep-grid-notes/codebase-map.md` §2; pitfalls
`/tmp/kilo/prep-grid-notes/pitfalls.md` §5, §6.

**Blocked by:** 01.

**Status:** resolved

- [x] `PocConfig.prep_variant` default "none" + study-values check from the registry
- [x] `bank_recipe`/`RECIPE_KEYS`/`runner.run` call-site threading
- [x] Both pinned test files updated; round-trip/mismatch/cache-path cases
- [x] Default-pin + unknown-variant runner tests
- [x] Full suite green on CPU

## Answer

- `prep_variant` joined the recipe seam: `runner.PocConfig.prep_variant`
  (default `"none"`); `runner.check_study_values` validates it against the
  preprocessing registry (single source of names) before any run dir exists;
  `patchcore.bank_recipe` takes the kwarg and `RECIPE_KEYS` went 17 → 18;
  `runner.run` threads `poc.prep_variant` into the builder call. The cache-key
  change falls out of `runner.bank_path` — no change needed there.
- The recipe-schema bump invalidates every cached bank exactly once: old metas
  lack the key and fail the completeness check naming it; the missing-key
  check was not made lenient for `prep_variant`. `night_run.py` untouched.
- Pins/cases shipped: `tests/test_bank_recipe.py` (18 keys, round-trip,
  drifted-variant load names the field + refit remedy),
  `tests/test_bank_cache_path.py` (`prep_variant` in `CHANGED` changes the
  hash, `set(CHANGED) == RECIPE_KEYS`), `tests/test_runner_coreset_mode.py`
  (default pin, unknown variant fails before run dir, changed variant → new
  bank path).
- Suite on CPU: 317 passed, 2 failed — the two known pre-existing night-plan
  baseline failures (`test_night_block_filter.py::test_g_block_sits_after_e_
  and_is_the_last_static_block`,
  `test_night_merged_sweep.py::test_merged_plan_is_a_small_frozen_knob_sweep`),
  unrelated to this ticket.
