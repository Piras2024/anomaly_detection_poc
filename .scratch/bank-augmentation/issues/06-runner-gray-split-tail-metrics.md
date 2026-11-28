# 06: runner wiring — gray-split arm + good-score tail metrics

**What to build:** wire the gray split and the tail metrics into the runner so
every run reports them and the gray arm actually changes training content.
Spec: `.scratch/bank-augmentation/spec.md` (Implementation Decisions →
"Gray-zone tag split", "Tail metrics", "Acceptance and default flip"; user
stories 18–23, 26–28). Codebase map:
`/tmp/kilo/bank-aug-notes/codebase-map.md` §4, §7.

- **Gray split wiring.** In `runner.run`'s training-row assembly
  (runner.py:254-256): when `poc.gray_split == "tag"`, run the ticket-02 pure
  function on the gray bucket — acceptable-tag rows join `train_rows`; the
  rest is the holdout. `gray_split="none"` is exactly today's behavior. The
  holdout is scored in-run against the fitted bank through the existing
  scoring seam (`scoring.score_rows`) and reported as its own summary section —
  diagnostic only: it never enters `evaluate_run`, go/no-go or headline
  metrics (precedent: `evaluation.gray_zone_report` is already outside
  go/no-go; `res.split == "gray"` filtering). The ammaccatura exclusion is
  surfaced as a data-QA finding — count and identities in the run log and the
  run's summary output — never buried.
- **Tail metrics.** Every run's metrics gain train-good and validation-good
  p95/p99/max anomaly scores. Train-good: scored post-fit through the existing
  `scoring.score_rows` seam (one extra scoring pass over the train set per run
  — accepted cost); validation-good: already exists as a by-product of
  threshold setting (`evaluation.val_good_scores`, evaluation.py:110-112).
  Columns land in `metrics.json` → `evaluation.summary_table` → night CSV
  (downstream consumers tolerate added columns; nothing reads positionally —
  update `night_report.py` column lists as needed).
- Scoring, operating-threshold setting, map aggregation and the latency rule
  are untouched (user story 14).

Tests: runner-level with synthetic manifests + fake extractor (prior art:
`tests/test_runner_artifacts.py` `run_once`, `tests/test_scoring_seam.py`);
assert: tail columns present in metrics for both good sets; gray-split="tag"
training set grows by the acceptable rows (and only those); holdout scored and
reported in its own section, excluded from go/no-go metrics; ammaccatura
finding present; gray-split="none" behavior byte-identical to today's
artifacts (scores.csv columns unchanged). Runner:
`/home/matteopiras/miniconda3/envs/anomaly-poc/bin/python tests/mini_pytest.py tests`.

**Blocked by:** 02, 04.

**Status:** resolved

- [x] `gray_split="tag"` wires the pure function into training-row assembly;
      "none" unchanged
- [x] Holdout scored in-run via the scoring seam; diagnostic-only (excluded
      from go/no-go and headline metrics)
- [x] ammaccatura QA finding surfaced in run log + summary
- [x] Train-good + validation-good p95/p99/max in metrics/summary; night CSV
      consumers tolerate the new columns; full suite passes

## Answer

`runner.run` applies `intake.split_gray_by_tag` at the training-row assembly
when `poc.gray_split == "tag"`; under "tag" the scored gray bucket IS the
holdout (acceptable rows joined training; ammaccatura rows are never scored —
their identities live in the `gray_excluded` metrics section + run log as the
QA finding; holdout per-image scores land in `scores.csv` under `bucket=gray`)
and is diagnostic-only — all go/no-go and score metrics match the val/test-only
arithmetic exactly (`median_ms`/`p95_ms` include holdout rows since the latency
rule itself is untouched, story 14). Tail metrics: pure `evaluation.tail_metrics`
feeds train-good (one extra `score_rows` pass) and validation-good
(`val_good_scores`) p95/p99/max into metrics.json → summary_table → night CSV
as a sibling dict (keeps `evaluate_run`'s characterized output untouched);
`night_report` gained the six tail columns (later fed by
`evaluation.TAIL_STATS` constants from the review-fix pass). Tests:
`tests/test_runner_gray_split_tail.py` (8) incl. combined
`augmentation="geo"` + `gray_split="tag"` runs. Commits `fc7d596`…`b84dcd3` on
`ba/06-runner-gray-split-tail`; merged as `bb00231` (clean auto-merge with
ticket 05's runner changes); suite 270 passed at the branch tip.
