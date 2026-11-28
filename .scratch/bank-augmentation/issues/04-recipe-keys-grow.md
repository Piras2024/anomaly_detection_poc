# 04: recipe schema grows — augmentation, aug_seed, gray_split (14 → 17 keys)

**What to build:** the shrunk recipe grows three always-present keys so a
bank's identity includes exactly the views its training data was seen through
and the gray policy that shaped it. Spec:
`.scratch/bank-augmentation/spec.md` (Implementation Decisions → "Recipe
schema", "Study configuration"; user stories 1, 9, 10, 11, 12, 20, 30).
Codebase map: `/tmp/kilo/bank-aug-notes/codebase-map.md` §2, §4.

- `bank_recipe` gains `augmentation="none"` ("none" | "geo" | "geo_photo"),
  `aug_seed=0` (integer) and `gray_split="none"` ("none" | "tag");
  `RECIPE_KEYS` 14 → 17. Every key always present, inapplicable as explicit
  null, mirroring the FPS-null precedent: `aug_seed` is stored as explicit
  null when `augmentation == "none"` (no draws happen); it is the integer when
  geo/geo_photo. `augmentation` and `gray_split` are never null.
- Study-level constants: `PocConfig` gains `augmentation: str = "none"`,
  `aug_seed: int = 0`, `gray_split: str = "none"` beside the coreset constants
  (runner.py:74-96); `runner.run` passes them into `bank_recipe` (runner.py:273-285).
  Experiment-design entries stay prep-only and untouched. Unknown
  `augmentation`/`gray_split` values fail loudly in the runner's validation
  (same style as the old mode check, before any run dir).
- The bank cache key already hashes the whole recipe (`runner.bank_path`,
  runner.py:131-139) — schema growth invalidates every cached bank exactly
  once, automatically. A recipe mismatch on load names the new fields and
  instructs to refit (automatic via the sorted `RECIPE_KEYS` iteration — test it).
- Downstream key tuples gain the three keys: `night_run.py` summary extra keys
  and `night_report.py` `POC_KEYS`.
- `runs_archive/` untouched.

Tests: new keys round-trip through the builder; the 17-key set with the null
semantics above; completeness check fails loudly listing missing keys;
mismatch-on-load names `augmentation`/`aug_seed`/`gray_split` + refit
instruction; cache path changes when any new key changes; study defaults pin.
Prior art + the two hard pins to update (`len(RECIPE_KEYS)`, `CHANGED` dict):
`tests/test_bank_recipe.py`, `tests/test_bank_cache_path.py`.
Runner: `/home/matteopiras/miniconda3/envs/anomaly-poc/bin/python tests/mini_pytest.py tests`.

**Blocked by:** 03.

**Status:** resolved

- [x] Three new keys always present; `aug_seed` explicit null on
      `augmentation="none"`; 17-key pin updated
- [x] `PocConfig` + runner recipe build carry the keys; unknown values fail
      loudly before any run dir
- [x] Mismatch-on-load names the new fields; cache key changes automatically
- [x] Night summary / night_report key tuples updated; full suite passes

## Answer

`RECIPE_KEYS` 14 → 17 with `augmentation`/`aug_seed`/`gray_split`; `aug_seed`
is stored explicit-null when `augmentation == "none"` (seed is inapplicable —
mirrors the FPS-null precedent; noted in the cache-path pin where flipping the
seed alone is a no-op by schema semantics). `PocConfig` gained the three study
fields plus `AUGMENTATIONS`/`GRAY_SPLITS` and `check_study_values` (loud,
before any run dir; the review-fix pass later added `aug_seed` int validation
and `RETIRED_FPS_KEYS` rejection). Cache invalidation is automatic (whole-
recipe hash); mismatch-on-load names the new fields. Night summary extra keys
and `night_report.POC_KEYS` carry the three keys. Tests:
`tests/test_bank_recipe.py`, `tests/test_bank_cache_path.py`,
`tests/test_runner_coreset_mode.py`. Commits `18dded7`…`eb246c0` on
`ba/04-recipe-keys-grow`; merged as `8b9cf56`; suite 270 passed at the branch
tip. Deviation: none material.
