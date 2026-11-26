# 02: recipe schema growth — coreset mode, size, epoch cap (17 → 20 keys)

**What to build:** the bank recipe grows three always-present keys:
`coreset_mode` ("fps" | "sequential"), `coreset_size`, `coreset_epochs` — one
flat dict where every key is always present, so two banks with the same recipe
stay interchangeable and a sequential bank can never be silently loaded where
an FPS bank was expected. Keys that do not apply to the selected mode are
stored as explicit not-applicable values, never dropped: `coreset_ratio`,
`pool_seed`, the GPU/CPU pool caps and the VRAM fraction become null on
sequential banks; `coreset_size`/`coreset_epochs` become null on FPS banks.
The exported key set grows from 17 to 20; the completeness check ("every key
present, null is a legitimate value") and the field-by-field comparison keep
working unchanged, and a recipe mismatch on load names the differing fields
including the new ones and instructs to refit. The bank cache key already
hashes the full recipe, so the schema growth invalidates every cached bank
exactly once and mode/size/epoch changes produce new keys automatically. FPS
stays the default mode; nothing else changes behavior.

**Blocked by:** None (can start immediately).

**Status:** resolved

- [x] The three new keys round-trip through the recipe builder; the exported
      key set is 20 and every builder output carries it
- [x] Inapplicable keys are null on each mode (sequential: ratio, pool seed,
      GPU/CPU pool caps, VRAM fraction; FPS: size, epochs)
- [x] Completeness check still fails loudly listing missing keys; loading with
      a mismatched recipe names drifted fields including the new ones and
      instructs to refit
- [x] Existing suites updated for the grown schema; the full test suite passes

## Answer

`bank_recipe` grew the three always-present keys with the study defaults
(`CORESET_MODE, CORESET_SIZE, CORESET_EPOCHS = "fps", 4096, 5` beside the pool
guards in patchcore.py) and normalizes inapplicable keys to explicit nulls per
mode — sequential banks null `coreset_ratio`/`pool_seed`/`pool_max_gpu`/
`pool_max_cpu`/`vram_fraction`, FPS banks null `coreset_size`/`coreset_epochs`
— so `RECIPE_KEYS` is now 20 keys, the completeness check and field-by-field
mismatch comparison (which name the new keys and instruct to refit) work
unchanged, and the recipe-hashed bank cache key invalidates all cached banks
exactly once. Commit `29a396c` ("feat: bank recipe grows coreset mode, size and
epoch cap (17 -> 20 keys)") on `sc/02-recipe-schema`; tests touched:
`tests/test_bank_recipe.py` (round-trip grown to 20 keys, key-set assert for
both modes, new sequential-nulls test, completeness + mismatch suites cover the
new keys, meta exposure asserts) and `tests/test_bank_cache_path.py` (CHANGED
became mode-aware kwargs overrides with a `set(CHANGED) == RECIPE_KEYS` pin).
Full suite: 22 passed / 0 failed. Deviation: none — fit dispatch on the mode is
deliberately untouched (later ticket); `runner.py` keeps building FPS recipes
via the defaults.
