# 05: Merged experiment notebook — run, gate, artifacts

**What to build:** As a POC operator, I want `run_merged_experiment.ipynb` — an
interface-only notebook like `run_experiments` (knobs in a cell, logic in the flat
modules) — that builds the merged pseudo-condition in memory, fits one bank
sequentially at high patch resolution, and answers the go/no-go: one model or two.
The runner and night pipeline stay untouched.

Notebook content:
- PocConfig with coreset_mode="sequential", coreset_size=4096, coreset_epochs=10.
- Design entry `merged_seq1024`: input 1024, layers layer1+layer2 (stride 4), crop on,
  rotation off, tiling off. Second entry `merged_seq1696` (input 1696) present but
  commented — uncomment only if the first run promises.
- Merged manifest built in memory via the ticket-03 builder on the framing-augmented
  manifest; loud asserts on the bucket counts before anything runs.
- The merged run goes through the normal runner (condition "merged"): its bank cache
  key (condition + config name + train file list + recipe) makes the merged bank
  automatically distinct from the per-condition banks; artifacts land in the standard
  runs directory (scores.csv, metrics.json, maps.npz + index) so existing audit
  tooling reads them unadapted.
- Operating threshold from the ticket-02 F1-max function on merged val (val-good as
  negatives, val-marked anomalies as positives — the existing evaluate_run path is
  NOT used for the decision).
- Per-condition gate via the ticket-04 recalibrated baselines (latest forate c6 run,
  latest non_forate c4notiled run): merged FPR and generic recall per condition not
  worse than baseline. Success criterion printed explicitly: merged AUROC within
  ~0.02 of the best per-condition model; failure → keep two models (documented in the
  notebook output).
- Score distributions and recall/FPR curves for the merged run (existing plot
  functions), heatmap contact sheet from the run dir, and the gray-zone report
  against the merged threshold.

**Two phases (dataset/ and poc_output/ are gitignored — they exist only in the main
checkout):**
- Phase A (your worktree): author the notebook + any thin module glue; suite green;
  merge the integration branch tip into your branch before reporting.
- Phase B (after your merger lands your branch on the integration branch): in the
  main checkout on the integration branch, execute the notebook end to end (GPU,
  `jupyter nbconvert --execute`), verify the merged run artifacts land in
  poc_output/runs and the gate verdicts print; commit the executed notebook on the
  integration branch.

**Blocked by:** 03 (merged builder), 04 (baseline recalibration).

**Status:** claimed

- [ ] Notebook is interface-only: knobs in a cell, logic in flat modules, runner and
      night pipeline untouched
- [ ] Bucket-count asserts fire loudly before any fitting (spec counts)
- [ ] merged_seq1024 active, merged_seq1696 present but commented
- [ ] Merged bank does not collide with per-condition banks (own cache key; a fresh
      bank is fit and saved under the standard banks dir)
- [ ] Operating threshold = F1-max on merged val pool; gate evaluated per condition
      (FPR and generic recall vs the recalibrated baselines) with the success
      criterion (AUROC within ~0.02 of best per-condition) printed explicitly
- [ ] Score distributions, recall/FPR curves, heatmap contact sheet and gray-zone
      report against the merged threshold all rendered
- [ ] Merged run artifacts in the standard runs directory, readable by existing
      audit tooling (scores.csv, metrics.json, maps.npz + index)
- [ ] Notebook executed end to end on GPU; executed notebook committed on the
      integration branch (Phase B)

## Answer

Phase A done in the worktree (branch `md/05-merged-notebook`, at the
`merged-dataset` tip `78f082f`; no dataset/poc_output there, so the notebook is
authored, not executed). **Phase B pending** — execute on GPU in the main
checkout after this branch merges into `merged-dataset`.

Notebook structure (`run_merged_experiment.ipynb`, 21 cells, interface-only
like `run_experiments.ipynb`):

1. intro (module table + how-to-run + artifacts/bank-cache note)
2. setup — `%autoreload`, imports, ROOT/OUT/RUNS_DIR/BANKS_DIR
3. knobs markdown
4. knobs — `PocConfig(coreset_mode="sequential", coreset_size=4096,
   coreset_epochs=10)`; `RUN_DESIGN` with `merged_seq1024` (input 1024,
   layer1+layer2, crop on, rotation off, tiling off) active; `merged_seq1696`
   commented with the when-to-uncomment note; seed 42
5. framing markdown
6. `framing.ensure(load_manifest(ROOT), ROOT, OUT/"framing.csv")` with
   PocConfig-consistent margin/mode
7. merged-manifest markdown
8. `intake.build_merged_manifest(manifest, seed=42)` + source-condition column
   (rel_path → original manifest condition; the builder rewrites condition to
   "merged" and keeps no source column) + re-check of the bucket counts via
   `intake.split_rows` against `intake.MERGED_EXPECTED_COUNTS` — the loud
   spec gate before anything fits
9. run markdown (bank cache keyed on condition "merged"; crop_rects passed
   as-is — no "merged" key needed)
10. `runner.run_design(RUN_DESIGN, "merged", merged, crop_rects, ...)` → res
11. threshold markdown
12. `evaluation.f1max_threshold` on merged val-good (neg) vs val-marked
    anomalies (bucket val, subset scrap, pos); evaluate_run's threshold NOT
    used
13. baselines markdown
14. latest `*_forate_c6` and `*_non_forate_c4notiled*` run dirs (latest by
    timestamp among glob matches), `evaluation.recalibrate_f1max` on each
    scores.csv
15. gate markdown
16. per-condition gate + success criterion (logic below)
17. figures markdown
18. `plots.score_distributions` + `plots.recall_fpr_curves` on merged + both
    baselines (signatures fit as-is; no wrapper needed, plots.py untouched)
19. `plots.contact_sheet(run_dir, ROOT)` for the merged run dir
20. gray-zone markdown
21. `evaluation.gray_zone_report(res, fpr_target=...)` AND gray flagged counts
    recomputed directly at the merged threshold (the function has no rule
    param; evaluation.py untouched)

Gate logic (cell 16): per source condition (merged rows split by the
source_condition column kept in the notebook), merged FPR = mean(score >=
merged threshold) over that condition's merged val-good, merged generic recall
= mean(score >= merged threshold) over ALL scraps of that condition (the same
all-scraps pool `recalibrate_f1max` uses for the baseline) — PASS/FAIL printed
per condition per criterion ("not worse than baseline": FPR <=, recall >=).
Then merged AUROC (val-good negatives vs all-scraps positives, same definition
as the baselines) vs best per-condition baseline AUROC: success = within
~0.02. All four per-condition criteria AND the success criterion must hold for
"VERDICT: GO — one merged model serves the line"; otherwise it prints
"VERDICT: NO-GO — the plan is to keep two models (one per condition)".

Validated without the dataset: `jupyter nbconvert --to script` + AST parse of
the code cells; assert-verified design entries (merged_seq1024 active,
merged_seq1696 commented) and all seam call sites present with no module logic
duplicated notebook-side; module import checks in the anomaly-poc env; seam
signatures checked against the calls; `just test` = 140 passed / 0 failed.
Not validable here: the actual run, bank cache behavior on real data, and the
printed verdicts (Phase B).

## Comments

2026-11-27 (coordinator): Phase B (GPU execution) handed to the user — the
first execution attempt hit CUDA OOM (an idle interactive kernel held 9.3 of
12 GiB) and the user took over: they will free the GPU and run
`run_merged_experiment.ipynb` themselves. The auto-retry was cancelled; the
notebook is merged on `merged-dataset` (merge `3cdb333`) and awaits the user's
run. Execution of a kernelspec gotcha worth keeping: run nbconvert with
`--ExecutePreprocessor.kernel_name=anomaly-poc` (a user kernelspec with the
env python's absolute argv) — the env's bare `jupyter` shim falls through to
the system nbconvert/python otherwise.
