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

**Status:** resolved

- [ ] Pure function, import-safe (no GPU, no files, no notebook state)
- [ ] Candidate grid identical in spirit to the run metrics': pooled-score quantiles
      1–99% (same construction as `evaluate_run`'s internal grid)
- [ ] Synthetic test series with known F1 argmax: perfect separation, partial overlap,
      imbalanced positives/negatives — the returned threshold maximizes F1 on the grid
- [ ] Zero positives (and empty inputs) raise loudly with a clear message
- [ ] Tests in the style of the existing threshold tests (CPU only, synthetic arrays,
      black-box); full suite green via `just test`

## Answer

Signature (evaluation.py, right after `threshold`):

    f1max_threshold(neg_scores, pos_scores) -> float

Semantics: returns the unrounded operating threshold maximizing F1 over the
candidate grid the run metrics use — `np.unique(np.quantile(pooled,
np.linspace(0.01, 0.99, 99)))` on the pooled scores (negatives + positives),
identical construction to `evaluate_run`'s internal grid — with val-good as
negatives, val anomalies as one generic positive class, and rejection at
`s >= t` (same rule as `evaluate_run`'s precision/recall/FPR arithmetic).
Rounding stays at the metric-dict edges, like `threshold()`.

Grid construction: pooled = concatenation of neg and pos scores; the 99
quantile levels 1%..99% are deduplicated via `np.unique`; F1 is computed per
candidate with the same `s >= t` prec/rec formulas `evaluate_run` uses;
`np.argmax` picks the first (lowest) maximizing candidate.

Loud failures (ValueError): empty negatives ("empty validation-good scores"),
zero positives ("no positive (val-anomaly) scores"), mirroring `threshold()`'s
empty-input contract.

Tests: tests/test_f1max_threshold.py — 6 black-box tests on synthetic arrays
(perfect separation F1 = 1.0, partial overlap at hand-enumerated F1 = 8/9,
imbalanced classes at hand-enumerated F1 = 0.8, plus the three failure
modes). Full suite: 120 passed, 0 failed.
