# 04: Notebooks become thin callers — sweep and go/no-go via the shared functions

**What to build:** the two notebooks stop re-deriving threshold and go/no-go arithmetic
inline. `baseline_med_diff.ipynb`: the FPR-sweep cell loops over the shared `threshold()`
function instead of inlining `np.quantile` — same sweep rows (fpr_target, soglia
display-rounded to 1 decimal, empirical FPR, per-defect recalls at the same display
rounding as today). `run_experiments.ipynb`: the go/no-go report cell calls `go_no_go()`
per summary row and renders its per-criterion verdicts; the cell's hand-rolled
`recall_cols` scan disappears, and with it the vacuous-PASS-on-rename failure mode; the
notebook-level annotations (heatmap_review = manual contact sheet, latency_budget = OPEN
QA q2) stay as annotations, not criteria. Notebook markdown that documents the threshold
rule points at the shared function. Committed cells carry cleared outputs.

A researcher rerunning either notebook sees the same tables as today on the same data —
only the ownership of the arithmetic moved into the evaluation module.

**Blocked by:** 01 (threshold function), 02 (go/no-go function).

**Status:** resolved

- [x] baseline_med_diff.ipynb FPR-sweep cell loops over `threshold()`; sweep table
      unchanged in shape and rounding
- [x] run_experiments.ipynb go/no-go cell renders `go_no_go()` per-criterion verdicts per
      summary row; manual annotations preserved; no inline criterion comparisons remain
- [x] No inline threshold quantile arithmetic remains in either notebook's thresholding
      cells; rule-documenting markdown points at the shared function
- [x] Committed notebook cells have cleared outputs; both notebooks remain valid JSON with
      unchanged cell count/structure outside the touched cells
- [x] Full suite green via the direct command (see Comments)

## Comments

- Context: spec `.scratch/threshold-gonogo/spec.md`; tickets 01 (threshold) and 02
  (go_no_go) provide the seams — import `evaluation` in the touched cells, do not duplicate
  arithmetic. The baseline notebook's distribution-histogram cells round the threshold for
  display (`thr:.1f`) — that stays display-layer rounding. The go/no-go markdown heading
  (study §4 defaults, to confirm with QA) stays accurate.
- Notebooks are plain JSON: edit sources with a script or by hand, keep the cell structure
  stable, clear outputs of touched cells only.
- Runtime: conda env `anomaly-poc`; suite runs via
  `/home/matteopiras/miniconda3/envs/anomaly-poc/bin/python tests/mini_pytest.py tests`
  (`just` crashes in this sandbox — DBus transient-scope; pytest is not pip-installable).

## Answer

Implemented on `tg/04-notebooks-thin-callers` (commit `4525654`), merged to
`threshold-gonogo` (fast-forward; suite green there: 56 passed, 0 failed).

- `baseline_med_diff.ipynb` cell 9: the sweep loops `evaluation.threshold(val_scores,
  target)` — identical row shape and display rounding (soglia 1 decimal, fpr 4, recalls 3).
- `run_experiments.ipynb` cell 27: renders `evaluation.go_no_go(r.to_dict())` per summary
  row as per-criterion `<criterion>_verdict` / `<criterion>_observed` columns;
  `heatmap_review` / `latency_budget` stay as annotations; the hand-rolled `recall_cols`
  scan (vacuous-PASS failure mode) is gone. Cell 12 markdown points at
  `evaluation.threshold()`. Outputs cleared on touched cells; cell counts unchanged
  (13 / 28); all untouched cells byte-identical (checked by a throwaway script in
  /tmp/kilo, red before / green after the edits).
- Implementer note: passed `r.to_dict()` (not the raw Series) to `go_no_go` — iterating a
  Series yields values, not keys, so the function needs dict semantics. Its git steps were
  blocked by the permission rule; the coordinator committed and merged.
