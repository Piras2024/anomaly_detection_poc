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

**Status:** resolved

- [x] patchcore: chunked-search helper (argmin bank index + NN distances) added next
      to `chunked_cdist_min`; `chunked_cdist_min` and all bank fit/save/load paths
      untouched
- [x] scoring: `reweight` pool per the recipe above; `num_neighbors=9` fixed constant;
      returned map identical across pools; `score_rows` public signature unchanged
- [x] Seam-2 tests: well-covered hot patch → strictly lower score (weight < 1);
      isolated embedding → full distance (weight ≈ 1); map identical across pools
- [x] max/topk/toppct regression: full suite green via the mini_pytest runner

## Comments

- Context: spec `.scratch/robust-score-pooling/spec.md` (Implementation Decisions →
  Reweighting, MemoryBank search helper); code `scoring.py` (`pool_score`,
  `_score_rows_global`), `patchcore.py` (`chunked_cdist_min`, `MemoryBank.score_image`);
  prior art `tests/test_scoring_seam.py` + `tests/seam_testkit.py`.
- Resolved on `robust-score-pooling` at commit `51fb5c5` (TDD by implementer subagent,
  coordinator committed): `patchcore.chunked_cdist_knn(a, b, k=1, chunk=4096)` — chunked
  top-k over the bank returning (distances ascending, indices); k=1 → argmin bank index
  + NN distance, k=9 → the support samples. `scoring.REWEIGHT_NEIGHBORS = 9` fixed
  constant; `pool_score(m, poc, f_j=None, bank=None)` gains the `reweight` branch: hot
  patch = smoothed-map argmax mapped back to its feature-grid cell via the exact inverse
  of bilinear align_corners=False; distances from that cell's backbone embedding to its
  9 nearest bank rows, ascending; `weight = (1 − softmax(distances))[0]`; image score =
  weight × map max. The global path passes `f_j=f[j], bank=bank`; `reweight` without
  them falls back to max (same rule as unknown pools); other pools ignore the kwargs →
  bit-identical; returned map identical across pools; `score_rows` signature unchanged;
  bank fit/save/load and recipe untouched (cache key unchanged).
- Tests: `tests/test_reweight_pool.py`, 3 Seam-2 tests with palette fake extractor +
  exact-geometry synthetic banks on CPU (dense 9-row shell at exactly D_HOT around the
  hot embedding → weight = 8/9, oracle `8/9 × D_HOT` — strictly lower than un-reweighted;
  lone row + 9 far rows → softmax[0] ≈ 0 → full distance; map identical max vs
  reweight). Device pin is per-call with restore (module-level `scoring.DEVICE = CPU`
  broke the runner_* suites that share the mini_pytest process — prior-art pattern
  adjusted). Suite: baseline 165 → red 1 failed → green 181 passed / 0 failed.
