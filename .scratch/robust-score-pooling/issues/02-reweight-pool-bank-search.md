# 02: `reweight` pool — anomalib contextual reweighting behind the scoring seam

**What to build:** Pool `reweight` reproduces anomalib PatchCore's contextual
reweighting (§2.3, `num_neighbors=9` — a fixed constant in the scoring module, NOT a
config knob). Recipe (spec Implementation Decisions): the global path's hottest patch
(anomaly-map argmax) → its backbone embedding → its nearest bank entry → that entry's
`num_neighbors=9` support samples in the bank → the distances from the hot patch
embedding to those support samples → `weight = (1 − softmax(distances))[0]` → image
score = weight × hot patch distance (the map-max value). The anomaly map returned in
the record is identical across pools (pooling affects only the image score). The tiled
path is untouched (already top-k over tiles).

The extra bank searches live behind the existing scoring seam: `patchcore.py` gains a
chunked-search helper next to the existing min-only `chunked_cdist_min` returning the
argmin bank index and the NN distances, chunked over the bank. Bank file format, bank
content and `bank_recipe` are untouched — scoring knobs are excluded from the recipe,
so the cache key never changes (cache hit on every pool sweep). `chunked_cdist_min`
itself stays as is.

How the feature map + bank reach the pooling step (extending `pool_score`'s signature
with optional args vs a reweight branch in the global path) is the implementer's
choice, as long as `score_rows`' public signature and record shape stay identical and
`max`/`topk`/`toppct` behavior stays bit-identical.

Tests (spec Testing Decisions, Seam 2 — `score_rows` against a small synthetic
MemoryBank on CPU): a hot patch whose embedding is well-covered by the bank
neighborhood scores strictly lower than the same patch distance un-reweighted
(weight < 1); an isolated embedding passes through at full distance (weight ≈ 1); the
returned map is identical across pools. Prior art: `tests/test_scoring_seam.py` +
`tests/seam_testkit.py` (CPU, fake input-dependent extractor, tiny synthetic bank,
tiny gray PNGs, no GPU, no dataset tree).

**Blocked by:** 01 (the pool dispatch chain it extends).

**Status:** ready-for-agent

- [ ] patchcore: chunked-search helper (argmin bank index + NN distances) added next
      to `chunked_cdist_min`; `chunked_cdist_min` and all bank fit/save/load paths
      untouched
- [ ] scoring: `reweight` pool per the recipe above; `num_neighbors=9` fixed constant;
      returned map identical across pools; `score_rows` public signature unchanged
- [ ] Seam-2 tests: well-covered hot patch → strictly lower score (weight < 1);
      isolated embedding → full distance (weight ≈ 1); map identical across pools
- [ ] max/topk/toppct regression: full suite green via the mini_pytest runner
