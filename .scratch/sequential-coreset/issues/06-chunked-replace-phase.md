# 06: chunked replace phase — one GEMM per chunk, host sync only on a replacement

**Status:** resolved

**Problem:** the builder's replace phase checks each incoming patch on its
own: an NN query against the bank plus a host sync, about 1 ms per patch on
the RTX 3080 Ti whatever the feature dim (bench_sequential_coreset.py:
1033 µs at D=1536, 673 µs at D=128, so the cost is launch and sync overhead,
not bandwidth). At input_size 1696 that is about 6.2 h per epoch of
replace-phase work alone, which makes the high-resolution experiments
impractical.

**What to build:** the builder evaluates incoming patches in chunks. The bank
only changes on a replacement, so between replacements the NN distances of a
whole chunk come from one GEMM against the bank, and the first patch whose NN
distance strictly exceeds the closest-pair distance is found with one host
sync. On a replacement, the replaced bank column is recomputed for the rest of
the chunk. Rows whose nearest neighbor was the evicted point get their row
minimum recomputed; every other row takes min(old NN, distance to the new
point). Decisions, their order, the replacement rule, the counters and the
early stop are unchanged. Only how the NN distances are computed changes.

Benchmark on the 3080 Ti, coreset 8192: about 2.4 µs per non-replacing patch
at D=1536 (about 430× faster). The decision check against the per-patch loop
gave an identical bank (1814 replacements over 3 epochs).

**Decision recorded:** decisions now come from a chunked GEMM instead of a
per-row NN query. In fp32 the two can round differently, so a near-tie
comparison could in principle flip. That was accepted: identical banks were
measured on the target GPU, and the strict comparison itself is unchanged.
Random projection was rejected: after chunking it saves seconds per epoch,
leaves replacement cost unchanged, and makes the decisions approximate (see
the benchmark).

**Acceptance:**

- [ ] All existing builder seam tests (the hand traces) stay green unchanged
- [ ] New hand traces where several replacements land in one chunk: a
      decision after a replacement uses the refreshed NN distances, both when
      the new point becomes a later patch's nearest neighbor and when the
      evicted point was
- [ ] Randomized streams with batch and chunk boundaries that don't line up
      give the same bank, replacement count and epochs as an independent
      per-patch fp64 oracle in the test
- [ ] Fit-dispatch, runner and determinism tests stay green
- [ ] On the GPU: the bench decision check still gives an identical bank;
      a real fit's per-epoch time drops accordingly

## Answer

`sequential_coreset` now runs the replace phase per chunk (branch
sc/06-chunked-replace). A small `_SeqState` holds the filled bank, row norms,
the |M|² distance matrix and the cached closest pair. Its `replace_chunk`
computes the chunk's NN distances with one `cdist` GEMM, finds the next
patch beyond the closest-pair distance with one host sync, and after each
replacement refreshes only the replaced column for the rest of the chunk
(full row minimum for rows whose NN was evicted). The fill phase copies whole
slices instead of single patches. `chunk` (default `SEQ_CHUNK = 4096`, a
4096 × coreset_size fp32 block) is a builder argument, not a recipe key:
decisions do not depend on it up to rounding. Counters, early stop, epoch cap
and the progress bar are unchanged, except that the bar now advances per
chunk.

Tests (tests/test_sequential_coreset.py): all ten hand traces unchanged and
green. Two new hand traces, each run at chunk 1, 2 and 4096 with the whole
stream as one batch: a replacement making the new point a later patch's NN
(a stale decision would replace) and a replacement evicting a later patch's
NN (a stale decision would not). A randomized test across 3 seeds compares
with an independent per-patch fp64 oracle, with batch 37, chunk 5 and fill 16
misaligned: same bank, replacements, epochs and patches_seen, with 29 to 33
replacements and 2 to 4 epochs. The new tests were first checked to pass
against the old per-patch builder. Full suite 51 passed (pytest and
mini_pytest, CPU).

CPU (Mac, coreset 1024, D=1536): 6.6 µs per non-replacing patch vs 1344 µs
before. bench_sequential_coreset.py's decision check now holds
`patchcore.sequential_coreset` itself to the per-patch reference builder:
identical on CPU. Still to check on the RTX 3080 Ti: the bench decision check
and a real fit's per-epoch time.
