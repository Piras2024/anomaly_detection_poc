# 05: sequential fit holds every patch feature in RAM — stream instead

**Status:** needs-triage

**Problem:** the spec promises that a sequential fit holds only the coreset
(plus its pairwise distance matrix) in memory (user story 7, "no patch pool
ever exists"). The global fit dispatch does not deliver that:
`MemoryBank.fit` in sequential mode collects every extracted batch into a
Python list of CPU tensors so that `sequential_coreset` can replay the stream
once per epoch. The full patch stream therefore sits in host RAM: a
materialized pool, just uncapped and in a list.

Size at the configs we want to run (forate, about 550 training images,
layer2+layer3 → D=1536, fp32 = 6 KB per patch):

| input_size | patches/img | total patches | host RAM |
|---|---|---|---|
| 448  | 56² = 3 136   | ~1.7 M | ~10 GB |
| 1024 | 128² = 16 384 | ~9 M   | ~55 GB |
| 1696 | 212² = 44 944 | ~25 M  | ~150 GB |

So the high-resolution global fits, which are the reason this mode exists,
run out of host memory, and step 2 (tiled parity) would make it worse.

**What to decide (grilling needed, hence needs-triage):** how the builder
gets a re-iterable stream without materializing it. Options:

1. **Re-extract every epoch.** The builder seam already takes an iterable, so
   pass a re-iterable object whose `__iter__` runs loader → extractor again.
   RAM is O(batch). Costs one forward pass per epoch, at most
   `coreset_epochs` (5) passes; early stopping usually ends sooner. Keeps
   determinism because the loader is manifest-ordered and the extractor runs
   in eval mode. Check that GPU forward is bit-stable across passes
   (cudnn.benchmark / nondeterministic kernels); if it is not, replay
   determinism breaks.
2. **fp16 in RAM.** Halves memory (still ~75 GB at 1696) and changes the
   fp32 comparison the spec requires to be paper-literal. Not enough on its
   own.
3. **Disk cache (memmap) of the features.** Constant RAM, one forward pass,
   but ~150 GB of disk at 1696. The spec lists "feature caching to disk" as
   out of scope, so this needs a spec change.

Leaning: option 1. It is the smallest change, matches the seam as designed
(the builder never knows about loaders), and needs no spec change.

**Acceptance (for option 1):**

- [ ] A sequential fit's peak host RAM is independent of the train-set size
      (O(batch + coreset)), not O(total patches)
- [ ] Same inputs → bit-identical bank as the current materializing path on
      CPU (the existing determinism and save/load tests stay green)
- [ ] Each epoch re-runs extraction; the bank meta counters
      (`patches_seen`, `epochs_run`, `replacements`) are unchanged in meaning
- [ ] The progress bars stay sensible: `patch features` per epoch, or folded
      into the `seq coreset e/N` bar
- [ ] CPU-only test with a fake extractor that counts forward calls: the
      extractor is called once per epoch, and no list of all batches is
      kept

**Related:** the per-patch closest-pair rescan in `sequential_coreset` was
fixed separately: the argmin over the |M|² matrix is now cached and recomputed
only after a replacement. One host sync per patch remains (the NN-distance
comparison). Vectorizing it per batch is possible but changes the numeric path
for the comparison, so it would need its own decision against the
"paper-literal fp32" rule.
