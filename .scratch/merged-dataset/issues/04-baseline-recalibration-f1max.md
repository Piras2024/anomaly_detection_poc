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

**Status:** ready-for-agent

- [ ] Pure helper: scores DataFrame in → recalibrated metrics out (FPR, generic recall,
      AUROC at the F1-max threshold), no file I/O inside
- [ ] Defect tags ignored: every scrap counts as one generic positive class
- [ ] Works on the existing baseline scores CSVs (forate c6, non_forate c4notiled in
      poc_output/runs — the notebook will pick the latest run per condition+config)
- [ ] Tests with synthetic scores frames (known threshold/FPR/recall relationships),
      CPU only, black-box; full suite green via `just test`
