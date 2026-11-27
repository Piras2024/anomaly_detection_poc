# 01: Threshold function — one owner for the operating threshold (quantile + rank)

**What to build:** the evaluation module gains `threshold(val_scores, fpr_target, rule="quantile")`:
THE owner of the operating-threshold computation, so a rule change applies to every report
at once. Rule "quantile" reproduces today's `(1 − fpr_target)` quantile of validation-good
scores bit-exactly — it is today's default. Rule "rank" is the regional study's official
rule: the k-th highest validation-good score with `k = floor(fpr_target · n)` — 213 good
images at 2 % → k = 4 → empirical FPR 1.88 % (the regional spec's arithmetic). The function
returns the UNROUNDED value; rounding stays at the metric-dict and display edges as today.
Empty validation-good raises (ValueError) — no silent NaN threshold, ever. The rank rule
with `k < 1` (FPR target below 1/n, so the rule could reject nothing) also raises loudly.
An unknown rule name raises.

Tests (spec Testing Decisions): synthetic score arrays only, CPU, no dataset, black-box
through the function — one seam per test. Cases: quantile rule matches a hand-computed
quantile on a known array (assert the exact value, not a rounded one); rank rule returns
exactly the k-th highest score with k = floor(fpr · n) (engineer an array where k is
unambiguous and check the empirical-FPR arithmetic k/n); empty input raises under both
rules; k < 1 raises; unknown rule raises; the return is unrounded.

**Blocked by:** None (can start immediately).

**Status:** resolved

- [x] `threshold(val_scores, fpr_target, rule="quantile")` in `evaluation.py`, returning
      the unrounded threshold as a float
- [x] rule="quantile" is bit-identical to today's `float(np.quantile(val_scores, 1 - fpr_target))`
- [x] rule="rank" returns the k-th highest score with k = floor(fpr_target · n); k < 1 raises
- [x] Empty input raises under both rules; unknown rule raises
- [x] tests/test_threshold.py: all cases above, synthetic arrays, CPU
- [x] Full suite green via the direct command (see Comments)

## Comments

- Context: spec `.scratch/threshold-gonogo/spec.md` (Implementation + Testing Decisions are
  binding); glossary `GLOSSARY.md` (operating threshold: quantile rule default, rank rule
  official). Current inline recomputations — the users that migrate onto this function in
  tickets 03–04, do NOT touch them here: `evaluation.py` (evaluate_run, resb_sensitivity
  thr_all/thr_clean, gray_zone_report), `plots.py` score_distributions display threshold,
  `baseline_med_diff.ipynb` FPR-sweep cell. Regional arithmetic source:
  `.scratch/patchcore-regionale/spec.md`.
- Prior art for test style: `tests/test_bank_recipe.py`, `tests/test_scoring_seam.py`
  (mini_pytest shim, synthetic inputs, one seam per test).
- Runtime: conda env `anomaly-poc`; suite runs via
  `/home/matteopiras/miniconda3/envs/anomaly-poc/bin/python tests/mini_pytest.py tests`
  (`just` crashes in this sandbox — DBus transient-scope; pytest is not pip-installable).
  Tests are written in canonical pytest style and collected by tests/mini_pytest.py.

## Answer

Implemented on `tg/01-threshold-function` (`2a1439a`, merged the go/no-go tip `cdaff80`
in as `d719e37`), merged to `threshold-gonogo` (merge commit; suite green there:
56 passed, 0 failed).

- `evaluation.threshold(val_scores, fpr_target, rule="quantile")`: quantile rule is the
  same `np.quantile(val, 1 - fpr_target)` call as before, bit-identical; rank rule sorts
  ascending and returns the k-th highest (`np.sort(val)[n - k]`, `k = floor(fpr · n)`).
- Returns an unrounded float. Raises `ValueError` on: empty input (both rules — names the
  silent-NaN failure), rank with k < 1 (reports k, n and fpr_target, says the rule rejects
  nothing), unknown rule (names the valid rules).
- `tests/test_threshold.py`: 6 tests — hand-computed quantile on a known array, exact
  k-th-highest + k/n arithmetic for rank, empty-input raises for both rules, k < 1 raises,
  unknown rule raises, unrounded return. All red-first per TDD.
