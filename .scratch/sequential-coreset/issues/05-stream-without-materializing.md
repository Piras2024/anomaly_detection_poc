# 05: sequential fit holds every patch feature in RAM — stream instead

**Status:** resolved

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

## Answer

Option 1 (re-extract every epoch), on branch sc/05-stream-without-materializing.
`MemoryBank.fit` in sequential mode now hands the builder a `_FeatureStream`:
a re-iterable object whose `__iter__` runs loader → extractor again and yields
one (B·h·w, D) batch at a time. Host memory is O(batch + coreset + |M|² matrix)
whatever the train-set size; the features also stay on the compute device
instead of going through the CPU. Cost: one forward pass per builder epoch (at
most `coreset_epochs`, early stop usually sooner). cuDNN is pinned to
deterministic / no-benchmark for the duration of the fit and restored
afterwards, so the passes agree bit for bit and the bank stays a pure function
of data + recipe. `sequential_coreset` is unchanged except for the progress
bar total: summed up front for a list, read from the stream's
`patches_per_epoch` after its first batch (the stream has no `__len__`, so
nothing iterates it just to count), and the first epoch's count from epoch 2
on. Bank meta counters are unchanged in meaning.

Tests (tests/test_fit_dispatch.py, CPU-only): a counting input-dependent
extractor shows the extractor runs once per loader batch per epoch over a
multi-epoch fit (`calls == epochs_run * len(loader)`, `epochs_run >= 2`), and
the streaming fit produces the same bank and meta as the builder over the same
batches held in memory. Full suite 48 passed (pytest and mini_pytest), run
locally on CPU torch. Not yet checked on GPU: peak host RAM and fit time at
input_size 1024/1696.

## Comments

**Follow-up fix (branch sc/05-fix-vram-double-buffer):** the first c4g1696
fit hit CUDA OOM on the RTX 3080 Ti (12 GB). Once features stopped going
through `.cpu()`, batch k stayed on the GPU during forward k+1: the
generator held the extractor output (~2.2 GB at 1696) across its `yield`,
and the builder's loop variable held the reshaped copy (~2.2 GB) until the
next batch arrived. On top of the forward's own peak (~4.8 GB) that is the
9.2 GB in the traceback. Fixed by dropping both references before the next
forward. The extractor call also runs under an explicit `no_grad`, and
`PatchFeatureExtractor.forward` frees its per-layer maps before
allocating the pooled output (output bit-identical). Expected fit peak at
1696 ≈ 5 GB + coreset structures. Two new CPU tests use weakrefs to assert
that no earlier feature map (fit level) and no earlier batch (builder level)
is alive when the next one is produced; both failed before the fix. Suite 53
passed.
