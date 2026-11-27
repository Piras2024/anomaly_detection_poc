# 04: Baseline recalibration under the F1-max rule

**What to build:** As a POC operator, I want the per-condition baseline runs (forate c6,
non_forate c4notiled) recalibrated with the same F1-max rule and generic anomalies from
their existing scores files, so that the merged go/no-go comparison is apples-to-apples
without re-running anything. A small pure helper takes one run's scores DataFrame,
uses the F1-max operating threshold (validation-good as negatives, all scraps as one
generic positive class — defect tags ignored) and returns the metrics that matter for
the per-condition gate: FPR and generic recall at that threshold (plus AUROC for the
success criterion). No rerun, no runner change; the baseline run dirs and their scores
stays the only input.

**Blocked by:** 02 (the recalibration calls the F1-max threshold function).

**Status:** resolved

- [ ] Pure helper: scores DataFrame in → recalibrated metrics out (FPR, generic recall,
      AUROC at the F1-max threshold), no file I/O inside
- [ ] Defect tags ignored: every scrap counts as one generic positive class
- [ ] Works on the existing baseline scores CSVs (forate c6, non_forate c4notiled in
      poc_output/runs — the notebook will pick the latest run per condition+config)
- [ ] Tests with synthetic scores frames (known threshold/FPR/recall relationships),
      CPU only, black-box; full suite green via `just test`

## Answer

- **Signature:** `evaluation.recalibrate_f1max(res) -> dict` — one run's scores
  DataFrame (runner.run schema) in, pure, no file I/O; lives in evaluation.py next to
  `f1max_threshold`, which it calls for the operating threshold.
- **Metric keys:** `threshold`, `fpr`, `recall`, `auroc`. Negatives: `bucket=="val" &
  subset=="good"` (via `val_good_scores`); positives: ALL `subset=="scrap"` rows as one
  generic class, defect tags ignored (single `recall` key, no `recall_*` families).
  Rejection at `s >= t`; AUROC over the same val-good + scrap pool; good rows outside
  the val bucket never join the negative pool; no val-good or no scraps raises loudly
  through `f1max_threshold`.
- **Rounding:** house style of the metrics dicts — `threshold`/`fpr`/`auroc` to 4
  decimals, `recall` to 3 (like `recall_*` in `evaluate_run`).
- **Tests:** tests/test_baseline_recalibration.py — synthetic frames, hand-computed
  expectations (perfect separation, partial overlap, imbalanced, tag-rename invariance,
  val-only negatives, rounding edge, loud failures). Suite 131 passed / 0 failed; also
  smoke-checked read-only on both real baseline scores.csv (forate c6: fpr 0.1878 /
  recall 0.898 / auroc 0.8992; non_forate c4notiled: fpr 0.0608 / recall 0.8 /
  auroc 0.9507).
