# 03: evaluate_run rule parameter + internal unification — outputs bit-identical

**What to build:** `evaluate_run` gains `rule="quantile"` as a trailing parameter and calls
the shared `threshold()` function instead of inlining `np.quantile`: the default output is
bit-identical to today — same keys, same values, same rounding — and the rank rule is
opt-in per call (the regional study calls it per rule and per region for its comparison
tables). The sensitivity report (`resb_sensitivity`: thr_all/thr_clean) and the gray-zone
report (`gray_zone_report`) switch to the shared threshold function internally: outputs
unchanged on non-empty frames, and their empty-validation-good paths now raise through the
shared function instead of silently producing a NaN threshold. `plots.py`
score_distributions switches its dashed display threshold to the shared function (quantile
rule, output unchanged). Rounding stays at the metric-dict edges as today — the threshold
function returns unrounded, evaluate_run rounds into the dict.

Tests: characterization-first. Before refactoring, record evaluate_run's default output on
a synthetic scores frame (hand-built: val-good rows + scrap rows with defect + a latency
column with a NaN warm-up entry) as a hardcoded snapshot — keys, values, rounding — and
assert the refactored output reproduces it exactly. Same snapshot discipline for
resb_sensitivity (with a small manifest frame carrying rel_path + res_code, some B-coded)
and gray_zone_report (frame with a gray split) on synthetic frames. Then: `rule="rank"`
derives threshold/fpr/recalls from the k-th-highest threshold (empirical-FPR arithmetic
k/n on the synthetic frame) while every other key behaves identically; unknown rule raises.

**Blocked by:** 01 (threshold function).

**Status:** resolved

- [x] `evaluate_run(res, fpr_target=0.02, rule="quantile")`: trailing rule parameter,
      threshold via the shared function, default output bit-identical
- [x] `resb_sensitivity` and `gray_zone_report` call the shared threshold function;
      outputs unchanged on non-empty synthetic frames; empty validation-good raises
- [x] `plots.py` score_distributions uses the shared threshold function (display unchanged)
- [x] Snapshot regression tests pin evaluate_run's default keys, values and rounding on a
      synthetic frame; rank-rule opt-in pinned by empirical-FPR arithmetic
- [x] Full suite green via the direct command (see Comments)

## Comments

- Context: spec `.scratch/threshold-gonogo/spec.md` (Implementation + Testing Decisions are
  binding); ticket 01's `threshold()` is the only threshold source allowed after this
  ticket — no `np.quantile(val, 1 - fpr_target)` inline recomputation remains in
  evaluation.py or plots.py (the F1-max candidate grid and latency quantiles are unrelated
  statistics, leave them). The regional notebook consumes evaluate_run per rule/region in a
  future effort — out of scope here. runner.py calls `evaluate_run(res, poc.fpr_target)`
  positionally — untouched, still valid.
- Prior art for test style: `tests/test_scoring_seam.py` (characterization/snapshot
  discipline, synthetic frames), `tests/test_bank_recipe.py` (mini_pytest shim).
- Runtime: conda env `anomaly-poc`; suite runs via
  `/home/matteopiras/miniconda3/envs/anomaly-poc/bin/python tests/mini_pytest.py tests`
  (`just` crashes in this sandbox — DBus transient-scope; pytest is not pip-installable).
  Tests are written in canonical pytest style and collected by tests/mini_pytest.py.

## Answer

Implemented on `tg/03-evaluate-run-rule-param` (commit `cd4cba4`), merged to
`threshold-gonogo` (merge commit; suite green there: 66 passed, 0 failed).
Characterization-first: snapshots recorded against the pre-refactor implementation, green
before the refactor, bit-identical after.

- `evaluate_run(res, fpr_target=0.02, rule="quantile")` — trailing rule parameter,
  threshold through the shared seam; runner's positional call at `runner.py` stays valid.
- `resb_sensitivity` (thr_all/thr_clean) and `gray_zone_report` on `threshold()`;
  `plots.score_distributions` display threshold on `threshold()` (imports it from
  evaluation). F1-max candidate grid and latency quantiles untouched (unrelated
  statistics). No inline `np.quantile(val, 1 - fpr_target)` remains in evaluation.py or
  plots.py.
- `tests/test_evaluate_run_rule.py` (10 tests): 3 recorded snapshots on a hand-built
  frame (213 val-good scores 1..213, 8 scrap in 2 families, NaN warm-up latency, 3 gray
  rows; default `threshold` 208.76 / `fpr` 0.0235; resb `thr_clean` 208.98; gray flags
  g2.png), gray-None path, rank opt-in (k = floor(0.02·213) = 4 → threshold 210.0, fpr
  round(4/213, 4) = 0.0188, other keys identical), unknown-rule raise, 3 empty-validation-
  good raises (plain-empty, all-ResB-coded, gray-report), plots dashed line pinned at a
  hand-computed exact quantile (50.0 on scores 1..51).
- Environment note: on this numpy version the pre-refactor empty paths raised IndexError
  from np.quantile rather than silently producing NaN; post-refactor they raise the
  intended loud ValueError("empty validation-good scores…") through the shared function.
- Implementer note: its git steps were blocked by the permission rule; the coordinator
  committed and merged.
