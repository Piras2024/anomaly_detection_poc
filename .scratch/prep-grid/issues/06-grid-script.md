# 06: grid script — standalone OFAT screening with Δ-table

**What to build:** one standalone import-safe script at the repo root (e.g.
`prep_grid.py`), **no arguments**, running the OFAT screening of spec
Implementation Decision "Grid script" for `forate` then `non_forate`:

- **Anchors**: the conditions' night twins — forate `c6` at 768/L12,
  non_forate `c4g1024` at 1024/L23 (design dicts like `night_run.TWIN`,
  `night_run.py:109`, built with the `g(...)` helper's keys — **do not import
  `night_run`**; it is not import-safe, pitfalls §7). Anchor = the twin's exact
  design name so the bank cache is served (rescoring-only when the cache
  holds; a missing cache pays the refit — accepted). Log per run whether the
  bank file existed before (pre-check via `runner.bank_path`).
- **Arms**: the twin's design renamed with a per-variant suffix (pick one
  scheme, e.g. name + `-pv{variant}`, and make sure `evaluation.latest_run_dir`
  anchored matching can never confuse arms/anchors/historical runs), same
  PocConfig with the arm's `prep_variant`.
- **Study PocConfig frozen at the twins' values** (spec story 19): night
  `PocConfig(crop_margin_px=120)` + sequential 8192×5 (`coreset_size=8192,
  coreset_epochs=5`), `score_pool="max"`, `patch_num_neighbors=1`,
  `augmentation="none"`, `gray_split="none"` — mirror `night_run.py:38,49-50`
  and the study-poc construction at `night_run.py:499-545`. `framing.ensure`
  must be called with the same margin (crop side → recipe → cache key,
  pitfalls §9).
- Flow: `runner.set_seed(42)`, read the manifest with the
  `intake.load_manifest` ritual, per condition `runner.run_design([entry],
  ...)` **one run at a time** with VRAM freed after each (reimplement the
  small `night_run.free_vram` helper locally; do not import night_run).
- **Δ-table** at the end, per condition, in the log: anchor and arms as rows,
  absolute AUROC / recall per defect family / FPR plus deltas against the
  anchor, read from each run's `metrics.json` (`runner.py:406-424`; rounding
  conventions `evaluation.py:141-146`). FPR at the study's 5% operating
  threshold recomputed from each run's `scores.csv` with
  `evaluation.threshold` at 0.05 (the `night_results.ipynb` ~line-768
  precedent). Numbers only — **no verdict, no flip, no history rewrite, no
  study defaults touched** (spec story 21; never touch `study_flips.json` /
  `apply_flip`).
- The night summary CSV carries the rows as usual: add `prep_variant` to the
  summary extras tuple `night_run.py:583-587` and `night_report.py:23-24`
  `POC_KEYS` (edit both files; the script itself must not import them).
- Import-safety and headless: everything in `main()` + `if __name__ ==
  "__main__"`; `matplotlib.use("Agg")` before importing runner (precedent
  `score_outliers.py:31-32`).

Validation (not unit tests — this is an experiment artifact): the script
compiles and imports without side effects on a machine without the dataset
tree; the Δ-table builder is exercised on synthetic `metrics.json` fixtures in
a temp dir (small offline test, e.g. `tests/test_prep_grid_table.py`) so the
join/delta logic is pinned without the dataset tree or GPU. Do **not** run the
night. Worktree note: `dataset/` and `poc_output/` are git-ignored — symlink
them from the main checkout (`ln -s /home/matteopiras/anomaly_detection_poc/dataset dataset`)
if you need find_root to resolve inside the worktree; the grid run itself
belongs to the researcher.

Context: spec `.scratch/prep-grid/spec.md` (Implementation Decision "Grid
script", "No automatic verdict", Further Notes "Budget", "Anchor re-run
departs from the reuse precedent on purpose"); map
`/tmp/kilo/prep-grid-notes/codebase-map.md` §3, §4, §8, §10; pitfalls
`/tmp/kilo/prep-grid-notes/pitfalls.md` §7, §9.

**Blocked by:** 03, 04.

**Status:** resolved

- [x] Standalone no-args script, both conditions in order, twins as anchors from cache
- [x] Six arms on the frozen night PocConfig, per-variant renamed designs
- [x] One run at a time, VRAM freed, cache-hit/refit logged
- [x] Δ-table (absolutes + deltas, 5%-threshold FPR) in the log; summary extras carry prep_variant
- [x] No verdict/flip/history rewrite; import-safe; Δ-table logic unit-tested on fixtures

## Answer

Standalone no-args `prep_grid.py` at the repo root runs forate then non_forate:
anchors = the twins (forate `c6` 768/L12, non_forate `c4g1024` 1024/L23) under
the night-frozen `PocConfig(crop_margin_px=120, coreset 8192×5, max/1-NN, clean
policy)`, bank served from cache when present (pre-checked via
`runner.bank_path` + logged); six arms `-pv{variant}` renamed twins; one run at
a time with a local `free_vram` after each. The Δ-table per condition is logged
with absolute AUROC / recall-per-family / FPR + deltas vs anchor, carrying both
the 2%-target FPR from `metrics.json` and the recomputed `fpr_5` from
`scores.csv`. Summary extras tuples in `night_run.py`/`night_report.py` carry
`prep_variant`. Import-safety verified from a dataset-free cwd; Δ-table builder
unit-tested on fixtures in `tests/test_prep_grid_table.py`; no
verdict/flip/history-rewrite paths. Arm-name safety: `latest_run_dir` matches
exact design-name tails and the `-pv` separator is never used by study plans,
so arms/anchors/history cannot collide (pinned by test). Merged as `178fb49`
into `prep-grid`; suite 329 passed / 2 failed (the two known pre-existing
night-plan baseline failures). Deviations: (a) local `g()` defaults
`layers=L23` mirroring `night_run.g`; (b) Δ-table carries both FPRs;
(c) `bank_precheck` reconstructs recipe + train rows exactly as `runner.run`
does (informational only; a pre-schema twin bank fails load-time completeness
into an accepted explicit refit); (d) Δ-table prints only when the anchor run
completed — failed runs log tracebacks and skip the table.

## Comments

- Code review (2026-11-30, integration branch) recorded, no code change: story 16's 'anchor served from cache (rescoring-only cost)' holds from the second night on — the first night pays one refit per anchor because the prep_variant recipe-key change invalidates every cached bank exactly once (spec-accepted under 'Recipe schema grows by one key'). Also: GLOSSARY's 'Anchor run' entry lists _Avoid: twin_; the review-pass reworded prep_grid.py prose to anchor language while keeping the twin design's config values factual — GLOSSARY itself stays untouched per spec Out of Scope. Review fixes landed in commit 69e7925: recipe derivation deduplicated into runner.bank_recipe_for (bank_precheck no longer re-derives it) and the Δ-table FPR columns renamed fpr_gonogo / fpr_0.05 (target-derived labels).
