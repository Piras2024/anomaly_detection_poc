# 07: experiment matrix + acceptance machinery (factorial arms, verdict, default flip)

**What to build:** the study machinery for the {baseline | gray-split} ×
{none | geo | geo+photo} factorial on both conditions, plus the acceptance
verdict and the default flip. Spec: `.scratch/bank-augmentation/spec.md`
(Implementation Decisions → "Experiment matrix", "Acceptance and default flip",
"Study configuration"; user stories 24, 25, 28, 29, 23; Further Notes → matrix
arithmetic). Codebase map: `/tmp/kilo/bank-aug-notes/codebase-map.md` §4.

- **Night-plan factorial entries.** `night_run.PLAN` gains 5 arms per condition
  (10 total), all at frozen knobs (coreset size 8192, epochs 5, no sweep):
  per condition {baseline | gray_split="tag"} × {"geo" | "geo_photo"} — the
  none cells are the existing un-augmented twins (forate c6, non_forate c4g1024,
  sequential 8192×5), **reused, not re-run**. Every arm is compared against its
  same-training-set control at identical fit knobs. Arms are passed as modified
  study configurations (`PocConfig` augmentation/aug_seed/gray_split fields)
  into the night runner; keep the label/tag conventions of the existing PLAN.
  A fixed `aug_seed` study constant feeds all augmented arms.
- **Acceptance verdict.** A pure function (beside `evaluation.go_no_go`) that,
  given an arm's metrics and its control's metrics, judges per condition:
  go/no-go non-inferiority (AUROC ≥ 0.95, recall ≥ 0.90 per defect family,
  FPR ≤ 0.02 on validation-good — reuse `evaluation.go_no_go`) AND a lower
  good-score tail (p99 AND max, on train-good AND validation-good). Emits the
  per-criterion verdicts and the per-condition winner (a passing arm) or none.
  Failing arms change nothing.
- **Default flip.** A passing arm becomes that condition's default recipe in
  the study configuration automatically — no separate migration: a small pure
  mechanism that, given the verdict output, produces the updated study
  configuration (the winning arm's `augmentation`/`aug_seed`/`gray_split` as
  the condition's defaults in the night plan / `PocConfig`); wire it so the
  flip is one step from the verdict, and report the flip in the run output.
- **Contamination readability.** A tiny helper that makes the held-out
  gray-zone verdict readable at a glance: held-out gray scores rising versus
  the baseline bank ⇒ the bank learned gray-zone appearance it should not
  have (arm vs control holdout summary from ticket 06's section).
- **The 10 real runs are launched by the researcher** via the night runner on
  the GPU box (`night_run` CLI machinery already selects conditions/blocks) —
  this ticket delivers the plan entries + verdict/flip machinery tested on
  synthetic metric dicts; the runs and their verdicts are the study's own
  artifacts, not unit tests (dataset tree not available in test environments).

Tests: CPU-only, synthetic metric dicts (prior art: `tests/test_go_no_go.py`,
`tests/test_evaluate_run_rule.py`, `tests/test_night_block_filter.py`): verdict
boundary cases (pass on both tails vs fail on one; non-inferiority gates),
per-condition judging, default-flip output, plan-entry helpers (labels, knobs
frozen, control pairing). Runner:
`/home/matteopiras/miniconda3/envs/anomaly-poc/bin/python tests/mini_pytest.py tests`.

**Blocked by:** 05, 06.

**Status:** resolved

- [x] 10 factorial plan entries (5 per condition) at frozen 8192×5 knobs;
      twins reused as controls, not re-run
- [x] Acceptance verdict: go/no-go non-inferiority AND lower tail (p99+max on
      train-good and validation-good), judged per condition
- [x] Passing arm flips that condition's default in the study configuration
      automatically; failing arms change nothing
- [x] Contamination readout (arm vs control held-out gray scores); full suite
      passes

## Answer

`evaluation.py`: pure `acceptance_verdict` (go/no-go gates reused + lower tail
on p99 AND max over train-good AND validation-good via `ACCEPTANCE_TAILS`),
`condition_winner` (first passing arm in plan order), `gray_contamination`
(arm vs control held-out gray readout). `night_run.py`: `factorial_plan`
builds the 5 arms per condition at frozen 8192×5 (twins reused as the
baseline-none controls; gray arms pair against the new gray-none arm, which is
itself judged against the twin — the factorial's training-set factor, per
story 24); `condition_verdict`/`condition_verdict_from_runs` judge per
condition; `flip_config` produces the winning study configuration and — after
the review-fix pass (story 29) — `persist_flip`/`apply_flip` land it
automatically: the winning `(augmentation, aug_seed, gray_split)` persists to
`poc_output/study_flips.json` and is applied on top of code defaults by the
night config assembly, logged via `format_applied_flip`; failing arms write
nothing. Caveat documented: a reused twin whose metrics.json predates the tail
schema surfaces loudly (names the control + the one-time re-run remedy). The
10 real GPU runs are the researcher's launch (`forate:H` / `non_forate:H`
select just the factorial arms). Tests: `tests/test_acceptance_verdict.py`,
`tests/test_gray_contamination.py`, `tests/test_night_factorial.py`,
`tests/test_night_flip.py`. Commits `9c9f34f`…`fa88cf2` on
`ba/07-matrix-acceptance`; merged as `c3a29e0`; suite 270 passed at the branch
tip.
