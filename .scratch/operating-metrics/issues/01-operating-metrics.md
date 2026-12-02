# 01: operating metrics + FP/FN selectors in `evaluation.py`

**What to build:** the operating-point metric helpers the masked notebooks
re-define in every generation, as pure tested functions in `evaluation.py`. As a
maintainer of the evaluation module I can compute, from score arrays and a
threshold: `operating_metrics(scrap_scores, val_scores, threshold) -> dict` with
keys exactly `rec_scrap`, `prec`, `f1` (recall over ALL scrap including untagged,
fp = validation-good at/above threshold, rounding 3, `rec` NaN on empty scrap,
`f1` = 0.0 — never NaN — when tp = 0 or tp + fp = 0);
`family_f1(defect_scores, val_scores, threshold) -> float` (same fp pool shared by
every family, rounded 3, same zero-alarm convention);
`group_labels(res) -> pd.Series` (subset == "scrap" → defect, else bucket == "val"
→ `good(val)`, else `gray`, index-aligned);
`false_positives(res, score, threshold)` / `false_negatives(res, score,
threshold)` (FP: val-good at/above threshold sorted score-descending; FN: test
scrap below threshold sorted score-ascending — the most severe miss first).
Reject-at-s >= t convention everywhere, matching `threshold`/`evaluate_run`.

Notebooks switch to the imports and delete the inline `gen_metrics`, `f1_family`,
the double `np.where` group derivation and the hand-rolled FP/FN sorting from all
six root notebooks (`patchcore_regionale_forate`, `patchcore_regionale_non-forate`,
both `_image_split` twins, both `_image_split_masked_only`); the stale-kernel
asserts that defended the kernel-side definitions go away with them. No verdict
logic, no changes to `evaluate_run`/`go_no_go`/`threshold`/`f1max_threshold`.

Tests: new `tests/test_operating_metrics.py`, black-box on synthetic score
arrays/Series (no files, no GPU), prior art `tests/test_f1_max_threshold.py` and
`tests/test_evaluate_run_rule.py`. Cases: untagged scrap counts into rec_scrap; fp
pool shared across families; f1 = 0.0 at zero alarms / zero points (never NaN);
rec NaN on empty scrap; rounding 3 on every returned value; group mapping for
every (bucket, subset) combination including test-good → gray and gray bucket →
gray; FP/FN ordering and bucket/subset filtering; s >= t boundary inclusivity;
order independence of the input rows.

Frozen by spec: `evaluate_run`, `go_no_go`, `threshold`, `f1max_threshold`,
`scoring.py`, `pixel_baseline.py`, `patchcore.py` — untouched.

Context: spec `.scratch/operating-metrics/spec.md` (Implementation Decisions,
Testing Decisions); prior art `evaluation.py` (`threshold`, `evaluate_run`,
rounding conventions), `tests/test_f1_max_threshold.py`.

Full suite green via
`/home/matteopiras/miniconda3/envs/anomaly-poc/bin/python tests/mini_pytest.py tests`.

**Blocked by:** None (can start immediately).

**Status:** ready-for-agent

- [ ] `evaluation.operating_metrics`, `evaluation.family_f1`, `evaluation.group_labels`, `evaluation.false_positives`, `evaluation.false_negatives` — pure, import-safe, docstrings carry the conventions
- [ ] `tests/test_operating_metrics.py` covers all spec cases, CPU-only black-box
- [ ] All six root notebooks import the helpers and carry no inline definitions; stale-kernel asserts removed
- [ ] Full suite green on CPU
