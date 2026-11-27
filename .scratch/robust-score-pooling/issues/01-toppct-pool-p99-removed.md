# 01: Pool knob core — `toppct` pool in, `p99` pool out, `score_toppct` config field

**What to build:** The image-score aggregation knob (`score_pool`) gains `toppct` and
loses `p99`. `PocConfig` gains `score_toppct: float = 0.01`; `score_pool` stays `"max"`
by default and `score_topk` stays 100, so every existing config and all previous runs
keep their semantics bit-for-bit. `pool_score` handles: `max` (map max — current
behavior, regression-pinned), `topk` (mean of the `score_topk` hottest pixels,
unchanged), `toppct` (mean of the hottest `score_toppct` FRACTION of map pixels —
AnomalyDINO `mean_top1p` semantics: for a 100×100 map the mean of its 100 hottest
pixels; pick and pin the exact rounding, e.g. ceil, in a test), and `p99` is REMOVED
(the branch disappears; unknown pools fall back to `max` as today). Scoring knobs are
excluded from the bank recipe: the poc dict serialization already carries new fields
automatically and the bank cache key never changes — sweeping pools costs rescoring
only, never a bank refit. The global path keeps calling `pool_score` on the smoothed
map; the tiled path is untouched.

Tests (spec Testing Decisions, Seam 1 — `pool_score` with synthetic maps, external
behavior only, no internal bookkeeping inspection): `toppct` equals the mean of the top
1% pixels (AnomalyDINO `mean_top1p` definition) on a synthetic map; `topk100` dilutes a
sub-k spike (a 10× spike over 25 px scores ~3× background, not 10×) while an extended
defect keeps its level; `max` regression equals the stored-map max.

**Blocked by:** None (can start immediately).

**Status:** ready-for-agent

- [ ] PocConfig: `score_toppct=0.01` added; `score_pool`/`score_topk` defaults
      unchanged; docstrings updated (max | topk | toppct — p99 gone)
- [ ] `pool_score`: `toppct` = mean of the hottest `score_toppct` fraction
      (AnomalyDINO `mean_top1p`); `p99` branch removed; `max`/`topk` bit-identical
- [ ] poc serialization carries the new field; bank recipe and cache key untouched
- [ ] Seam-1 tests: toppct == mean of top 1% pixels; topk100 sub-k-spike dilution
      (~3× not 10×) while an extended defect keeps its level; max regression == map max
- [ ] Full suite green via the mini_pytest runner (conda env `anomaly-poc`)
