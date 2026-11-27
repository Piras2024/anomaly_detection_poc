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

**Status:** ready-for-agent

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
