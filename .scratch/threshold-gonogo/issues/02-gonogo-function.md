# 02: Go/no-go as a function — metrics to per-criterion verdicts

**What to build:** the evaluation module gains `go_no_go(metrics, auroc_min=0.95,
recall_min=0.90, fpr_max=0.02)`: the study's acceptance rule (study §4) as a function from
a metrics dict to per-criterion verdicts. Image AUROC ≥ 0.95; recall ≥ 0.90 per defect
family (every `recall_*` metric key except `recall_untagged`); empirical FPR ≤ 0.02 — the
study constants as defaults, overridable by the caller. The result exposes one PASS/FAIL
verdict per criterion (AUROC, each recall family, FPR) with the observed value alongside,
so an audit shows WHICH criterion failed instead of a single opaque pass/fail. Finding
zero recall families — no `recall_*` keys besides `recall_untagged`, exactly what a metric
column rename produces today — raises loudly: the vacuous PASS must become impossible.

Tests: hand-built metrics dicts only, CPU, no frames, no runs. Cases: boundary values map
correctly (exactly-at-limit PASSes — 0.95 AUROC, 0.90 recall, 0.02 FPR — and just-beyond
FAILs); each criterion fails independently without masking the others; the zero-recall-
families dict raises; overridable constants flip verdicts; every verdict carries its
observed value (audit shape).

**Blocked by:** None (can start immediately).

**Status:** ready-for-agent

- [ ] `go_no_go(metrics, auroc_min=0.95, recall_min=0.90, fpr_max=0.02)` in `evaluation.py`
      returning per-criterion PASS/FAIL verdicts with observed values
- [ ] Recall families = `recall_*` keys except `recall_untagged`; zero families raises loudly
- [ ] Study constants are defaults, overridable by the caller
- [ ] tests/test_go_no_go.py: boundary mapping, independent failures, zero-families raise,
      overrides, audit shape — hand-built dicts, CPU
- [ ] Full suite green via the direct command (see Comments)

## Comments

- Context: spec `.scratch/threshold-gonogo/spec.md` (Implementation + Testing Decisions are
  binding); glossary `GLOSSARY.md` (go/no-go). Today the rule lives only in
  `run_experiments.ipynb` go/no-go cell — `recall_cols` scan + three inline comparisons,
  vacuous PASS on rename. That cell migrates onto this function in ticket 04; do NOT touch
  the notebook here. Metrics-dict shape: see `evaluate_run` in `evaluation.py` (keys
  threshold/fpr/auroc/f1_max/median_ms/p95_ms/recall_<defect>).
- Prior art for test style: `tests/test_bank_recipe.py`, `tests/test_scoring_seam.py`
  (mini_pytest shim, synthetic inputs, one seam per test).
- Runtime: conda env `anomaly-poc`; suite runs via
  `/home/matteopiras/miniconda3/envs/anomaly-poc/bin/python tests/mini_pytest.py tests`
  (`just` crashes in this sandbox — DBus transient-scope; pytest is not pip-installable).
  Tests are written in canonical pytest style and collected by tests/mini_pytest.py.
