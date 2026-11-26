# 03: global fit dispatch — sequential mode streams the builder, FPS untouched

**What to build:** the memory-bank fit keeps its public interface (extractor,
loader, recipe) and dispatches on the recipe's coreset mode. FPS keeps the
current pool + random per-image sampling + greedy farthest-point path with its
pool caps, byte-for-byte. Sequential feeds extracted patch batches straight
into the sequential builder seam on the fit device: no patch pool ever exists,
so the pool guards and pool seed are skipped entirely and bank content becomes
a deterministic function of the manifest-ordered training data and the recipe —
no seeded RNG, no GPU-dependent pool cap; two fits from the same inputs produce
bit-identical banks. The finalized meta comes from the builder (its four
counters on top of the recipe, with no FPS pool counter); a sequential bank's
`bank_patches` ≤ `coreset_size` and `patches_seen` ≥ `bank_patches`. Order
dependence is mitigated by the builder's multi-epoch early stopping; a train
set smaller than the coreset size simply becomes the whole coreset. Save/load
round-trips with equal scores and identical meta; scoring stays completely
untouched by the mode.

**Blocked by:** 01 (sequential builder seam), 02 (recipe schema growth).

**Status:** resolved

- [ ] Fit dispatches on the recipe's coreset mode; the FPS path's behavior,
      meta and counters are unchanged
- [ ] Sequential fit: patch batches stream into the builder in manifest order;
      no pool list, no per-image sampling, no pool-cap or VRAM-fraction
      arithmetic anywhere in the sequential path
- [ ] Sequential bank of at most `coreset_size` patches; tiny train set becomes
      the whole coreset without misbehaving
- [ ] Two sequential fits from the same inputs produce bit-identical banks
- [ ] Sequential meta carries the builder counters, consistent
      (`bank_patches` ≤ `coreset_size`, `patches_seen` ≥ `bank_patches`), and
      no FPS pool counter
- [ ] Save/load round-trip: equal scores, identical meta; loading with a
      mismatched recipe (changed `coreset_size` or `coreset_mode`) names the
      drifted fields and instructs to refit
- [ ] CPU-only black-box seam tests (fixed fake extractor, synthetic loader,
      tiny tensors, no dataset tree, no GPU)

## Answer

`MemoryBank.fit` now dispatches on the recipe's `coreset_mode` (commit 97177b1
on sc/03-fit-dispatch): the FPS statements are byte-for-byte unchanged, and the
sequential branch extracts the per-loader-batch patch tensors in manifest
order into a re-iterable list (the builder replays the stream once per epoch)
handed straight to `sequential_coreset` on the fit device — no pool list, no
per-image sampling, no rng, no pool-cap/VRAM-fraction arithmetic; the
builder's finalized meta (bank_patches, patches_seen, replacements,
epochs_run, no pool_patches) becomes the bank meta. Covered by
tests/test_fit_dispatch.py (6 CPU-only black-box seam tests: builder counters,
pool_max ignored, bit-identical refits, tiny train set = whole coreset,
save/load round-trip with equal scores + identical meta, drifted
coreset_size/coreset_mode named with a refit instruction, FPS meta guard);
full suite 38 passed / 0 failed. runner.py untouched (tiled+sequential comes
with ticket 04).
