# 02: Operating threshold F1-max (pure function)

**What to build:** As a POC operator, I want a pure, import-safe evaluation function
that takes negative scores (validation-good) and positive scores (val anomalies) and
returns the operating threshold maximizing F1 on the same candidate grid the run
metrics use (quantiles 1–99% of the pooled scores), so that the merged experiment's
threshold reflects the precision/recall trade-off instead of a raw FPR quantile.
The existing `evaluate_run` and its internal `f1_max` stay untouched — this is a new,
separate seam the merged notebook will call. Zero positives (and empty inputs) must
fail loudly, never silently return a vacuous threshold.

**Blocked by:** None (can start immediately).

**Status:** ready-for-agent

- [ ] Pure function, import-safe (no GPU, no files, no notebook state)
- [ ] Candidate grid identical in spirit to the run metrics': pooled-score quantiles
      1–99% (same construction as `evaluate_run`'s internal grid)
- [ ] Synthetic test series with known F1 argmax: perfect separation, partial overlap,
      imbalanced positives/negatives — the returned threshold maximizes F1 on the grid
- [ ] Zero positives (and empty inputs) raise loudly with a clear message
- [ ] Tests in the style of the existing threshold tests (CPU only, synthetic arrays,
      black-box); full suite green via `just test`
