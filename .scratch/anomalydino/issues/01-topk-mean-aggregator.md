# 01: top-1 % mean image aggregator on the WRN anomaly maps

**What to build:** an image-score aggregator option next to the current one (global path:
`amap.max()` in `scoring._score_rows_global`; tiled path: mean of the top-k tile maxima):
the mean of the top q % of the anomaly-map values (AnomalyDINO default q = 1 %), applied
to the same smoothed map. It is a scoring parameter, not a bank recipe field: an existing
bank must be rescorable with either aggregator without refitting. Run it on the c5r bank
(and the regional masked variant if it is cheap) and compare with the max.

**Blocked by:** None (can start immediately).

**Status:** needs-triage

- [ ] Aggregator selectable from the study config / `PocConfig`, default unchanged (max)
- [ ] Global path: top-q % mean over the full map; regional path: over the region mask
      only (satellite holes excluded as today)
- [ ] q = 1 % default, overridable; q → single pixel reproduces the max exactly (test)
- [ ] CPU-only test on a crafted map: hand-computed top-q % mean matches
- [ ] Result table c5r max vs c5r top-1 % (AUROC, recall × 3 families, FPR, rank and
      quantile thresholds), plus baseline BORDI row
- [ ] Verdict recorded under `## Answer`: does the aggregator alone move recall?
