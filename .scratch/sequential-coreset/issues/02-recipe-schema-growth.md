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

**Status:** ready-for-agent

- [ ] The three new keys round-trip through the recipe builder; the exported
      key set is 20 and every builder output carries it
- [ ] Inapplicable keys are null on each mode (sequential: ratio, pool seed,
      GPU/CPU pool caps, VRAM fraction; FPS: size, epochs)
- [ ] Completeness check still fails loudly listing missing keys; loading with
      a mismatched recipe names drifted fields including the new ones and
      instructs to refit
- [ ] Existing suites updated for the grown schema; the full test suite passes
