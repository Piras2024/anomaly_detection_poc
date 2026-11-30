# 03: the consistency table — new runs at 5% + seed-42 anchor rows

**Status:** ready-for-agent
**Blocked by:** 02 (notebook exists with knobs, resplits, CSVs and the 6 runs).

**What to build:** the final table cell(s) at the bottom of
`split_consistency.ipynb` — ONE displayed table, the study's entire deliverable:
rows = 2 conditions × (seed 42 anchor + seeds 1, 2, 3) = 8 rows. The reading is by
eye; there must be NO verdict logic anywhere (no go_no_go, no PASS/FAIL, no
threshold commentary that judges — spec story 14).

Columns (spec, in order; identifier columns condition/config before `seed`):
`condition, config, seed, threshold, fpr, auroc, f1_max, recall, precision,
n_train_good, n_val_good, recall_ammaccatura, recall_bave, recall_graffio,
recall_untagged, median_ms`.

New-run rows (seeds 1–3, both conditions):
- run dir via `evaluation.latest_run_dir(RUNS, condition, "c6s1")`-style anchored
  picks (the suffixed names make the pick unambiguous);
- from `metrics.json` (born at the 5% threshold — `PocConfig.fpr_target=0.05`):
  threshold, realized fpr, auroc, f1_max, per-family `recall_*`, median_ms;
- from `scores.csv` at the run's threshold: generic recall = fraction of ALL scrap
  scores ≥ threshold (ammaccatura+bave+graffio+untagged, the same pool
  evaluate_run uses) and generic precision = scrap≥thr / (scrap≥thr +
  val-good≥thr), val-good = bucket val & subset good;
- n_train_good / n_val_good from the resplit manifests via `intake.split_rows`
  (train = len(buckets["train"])); seed = the seed actually used (documenting any
  collision advance).

Anchor rows (seed 42): forate c6 → run `20261128_042013`; non_forate c4g1696 →
run `20261128_052604`. Recompute EVERYTHING from their historical `scores.csv` at
the quantile 5% threshold of their val-good via `evaluation.evaluate_run(scores,
fpr_target=0.05)` — the one call returning threshold, fpr, auroc, f1_max,
per-family recall and median_ms, the same rule as night_results.ipynb cell 5
(their metrics.json numbers are 2% ones — do NOT read them); generic precision
from scores.csv at that threshold; n_train_good / n_val_good from the original
manifest through `intake.split_rows` (the split the anchor run actually
trained/scored on). Definitions (spec): AUROC and F1-max are threshold-free
(negatives = val-good, positives = all scrap); a markdown line under the table
reminds that these 5% anchor numbers must not be compared with the 2%
leaderboard.

Verification without GPU: the anchor-row path is fully executable on CPU in the
MAIN checkout — the two historical run dirs exist under poc_output/runs with
scores.csv; build the two anchor rows and sanity-check them (realized fpr near
5%: one 187-good val step is ~0.5% — coarse quantile steps on small val pools are
the data, not an error). The new-run path shares the row-building code; exercise
it against the anchor runs' schema where possible (e.g. a temporary fake s1 run
dir is acceptable locally, but do not commit anything under poc_output — it is
gitignored and machine-local). GPU runs stay with the operator (notebook header,
ticket 02).

- Context: spec `.scratch/split-consistency/spec.md` (Implementation Decisions
  "Tabella finale" and "Definizioni della tabella" are binding; Further Notes on
  quantile step coarseness and the 2%-vs-5% break). Column semantics:
  `evaluation.evaluate_run`, `evaluation.threshold`, night_results.ipynb cells 5
  and 22 (precision-at-threshold pattern).
- Prior art: night_results.ipynb cell 5 (5% recompute from scores.csv),
  `evaluation.evaluate_run` (the engine you must reuse, not re-implement).
- Runtime: conda env `anomaly-poc`
  (`/home/matteopiras/miniconda3/envs/anomaly-poc/bin/python`). For a CPU dry-run
  of the anchor path, a scratch script in /tmp/kilo reading the main checkout's
  poc_output is fine; the committed artifact is only the notebook.
- Out of scope: any module change; the run cells (ticket 02); verdict logic;
  executing the 6 GPU runs.

## Answer
