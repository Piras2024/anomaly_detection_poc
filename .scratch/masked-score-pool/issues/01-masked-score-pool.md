# 01: masked score aggregations in `scoring.py`

**What to build:** the in-mask pooling the masked notebooks re-define as
`aggregate(cmap, m)` in every generation, as one tested pure function beside
`pool_score`. As a maintainer of the scoring module I can compute, from a smoothed
map, a validity mask and a poc-like carrier:
`scoring.masked_aggregations(cmap, valid, poc) -> dict` with keys exactly
`masked_max`, `masked_toppct`, `valid_empty`:

- `masked_toppct`: mean of the top `k` in-mask values with
  `k = max(1, min(int(np.ceil(poc.score_toppct * v.size)), v.size))` — the same
  clamp and the same `_topk_mean` arithmetic as the global `toppct` pool; the
  whole-map values are the fallback when the mask is empty.
- `masked_max`: `cmap[valid].max()`; the map minimum is the fallback when the mask
  is empty.
- `valid_empty`: `not valid.any()` — an audit flag, not a score.

At a full mask, `masked_toppct` must equal `pool_score`'s `toppct` result (the
docstring states the equivalence, the test pins it). The function takes the
validity mask, never geometry fractions — the caller keeps composing `anelli` via
`pixel_baseline.project_masks` + `region_variant_mask` with experiment-owned
`MASK_KW`. `pool_score` itself is untouched; `poc` is read duck-typed on
`score_toppct` only.

All six root notebooks switch to `scoring.masked_aggregations(...)` (spread into
the §4 records) and delete the inline `aggregate` definitions; the drift already
observed between the two masked_only twins (non_forate lacks `masked_max`)
disappears by construction. The stale-kernel asserts on the `scores` columns are
removed.

Tests: new `tests/test_masked_score_pool.py`, black-box on synthetic maps and
masks with a fake poc (only `score_toppct`), no files, no GPU; prior art
`tests/test_score_pooling.py`. Cases: exact top-k in-mask mean on toy maps; clamp
at k ∈ [1, n] (single-pixel mask; overshooting pct); both empty-mask fallbacks with
`valid_empty` True; `valid_empty` False on a live mask; full-mask equivalence with
`pool_score("toppct")`; exact masked_max; arbitrary square map shapes.

Frozen by spec: `pool_score`, `scoring.score_rows` (both paths), `pixel_baseline.py`,
`patchcore.py`, `evaluation.py`, `runner.py` — untouched.

Context: spec `.scratch/masked-score-pool/spec.md` (Implementation Decisions,
Testing Decisions); prior art `scoring.py` (`pool_score`, `_topk_mean`),
`tests/test_score_pooling.py`.

Full suite green via
`/home/matteopiras/miniconda3/envs/anomaly-poc/bin/python tests/mini_pytest.py tests`.

**Blocked by:** None (can start immediately).

**Status:** ready-for-agent

- [ ] `scoring.masked_aggregations(cmap, valid, poc)` — pure, import-safe, docstring states the in-mask-only rule and the full-mask equivalence
- [ ] `tests/test_masked_score_pool.py` covers all spec cases, CPU-only black-box
- [ ] All six root notebooks import the function and carry no inline `aggregate`
- [ ] Full suite green on CPU
