# 02: split_consistency.ipynb — resplit knobs, assignment CSVs, the 6 runs

**Status:** ready-for-agent
**Blocked by:** 01 (intake resplit function + distinct-resplits helper).

**What to build:** the new root-level notebook `split_consistency.ipynb`, in the
style of the existing root notebooks (`run_experiments.ipynb`,
`run_merged_experiment.ipynb`): a markdown header with the module-role table and a
"How to run" section, knobs in the first code cell, flat-module imports, logic in
the modules, runs in-process one at a time with VRAM freed between runs. No changes
to any module — the notebook is a pure caller of `framing`, `intake` (ticket 01's
resplit seam), `runner`, `evaluation`.

Structure:
1. **Header markdown** — what the notebook does (split-variance consistency study
   for the two night leaders), module-role table, How to run: main checkout only
   (`dataset/` and `poc_output/` live there), `conda activate anomaly-poc`, run top
   to bottom; the 6 GPU runs take ~6–8 min each for c6 and ~15–20 min for c4g1696,
   ~1.5 h total; execution on the GPU box is the study's evidence.
2. **Knob cell** — the whole experiment in one place: `SEEDS = (1, 2, 3)` nominal
   (collision may advance, documented), anchor seed 42, `FPR_TARGET = 0.05`,
   crop margin 120, and the two condition blocks:
   - forate c6: design entry `{"name": f"c6s{k}", "input_size": 768,
     "layers": ["layer1", "layer2"], "crop": True, "rotation": False,
     "tiling": False}`, `score_pool="toppct"` (score_toppct stays the 0.01 default);
   - non_forate c4g1696: `{"name": f"c4g1696s{k}", "input_size": 1696,
     "layers": ["layer2", "layer3"], "crop": True, "rotation": False,
     "tiling": False}`, `score_pool="max"`;
   - shared `PocConfig`: `fpr_target=0.05`, `crop_margin_px=120`,
     `coreset_size=8192`, `coreset_epochs=5`, `augmentation="none"`,
     `gray_split="none"`, `score_sigma=4.0` (remaining defaults stand:
     backbone, crop_mode auto, patch_num_neighbors 1).
3. **Load + framing** — `intake.load_manifest` + `framing.ensure(...,
   crop_margin_px=120)` (cached, margin matching the night twins' crop rects).
4. **Resplits + audit files** — per condition: `intake.distinct_resplits` (ticket
   01) over nominal seeds 1, 2, 3 against the anchor; assert/print the val-tray
   sets (and that the greedy at seed 42 on the loaded manifest reproduces the
   on-disk good split — the anchor sanity check); save each seed's assignment as
   `poc_output/split_assignments_seed<k>.csv` (rel_path → split, both conditions'
   rows so any repeat can be audited/replayed); print n train-good / n val-good
   per condition per seed (spec story 12: thin-val readability, e.g. forate's
   50-image tray entering val). The assignments CSVs are the explicit audit trail;
   run dirs only carry scores.csv.
5. **The 6 runs** — through the existing `runner.run_design` seam, one design
   entry per run, the condition's resplit manifest as `manifest`, framing's
   `crop_rects` as `crop_rects`, one run at a time, VRAM freed between runs (the
   established run_experiments pattern). Bank note (one markdown line, no code):
   `fpr_target` does not enter the bank recipe and the fresh training lists hash
   to new bank keys automatically — no stale reuse, no cache work needed.
6. The suffixed config names (`c6s1..s3`, `c4g1696s1..s3`) keep
   `evaluation.latest_run_dir`'s anchored {condition}_{config} match from ever
   shadowing the night's judged runs (c6, c4g1696, c6var* share no full name).

No verdict logic anywhere in the notebook; no comparison against the historical 2%
leaderboard numbers (different split — the anchor is the table's own rows,
ticket 03).

- Context: spec `.scratch/split-consistency/spec.md` (Implementation Decisions
  "Run", "PocConfig", "Vista di scoring", "Nomi config suffissati", "L'assignment
  per seed è salvato" are binding). Anchor runs (existing on disk, for ticket 03
  and for the crop-rect sanity): `poc_output/runs/20261128_042013_forate_c6`
  (768, layer1+2, toppct, crop_side 1696) and
  `poc_output/runs/20261128_052604_non_forate_c4g1696` (1696, layer2+3, max,
  crop_side 1700), both margin 120 / 8192×5 / aug none / gray none / σ4.
- Prior art for structure and run cells: `run_merged_experiment.ipynb` (header,
  knobs, framing.ensure call, run_design call), `run_experiments.ipynb` (one run
  per cell, VRAM freed between runs), `night_results.ipynb` cell 5 (the 5%
  recompute style — ticket 03 uses it).
- Runtime: this environment has NO GPU — you cannot execute the run cells. Verify
  by: (a) the notebook's CPU cells (header → resplits → CSVs) executing cleanly in
  the MAIN checkout with the conda env python (read-only on poc_output apart from
  the assignments CSVs it writes — that is expected behavior, do them in the main
  checkout, then `git checkout` nothing: poc_output is gitignored); (b) jupytext-
  style structural review of the run cells against the runner's signature
  (`runner.run_design(design, condition, manifest, crop_rects, root, banks_dir,
  poc=...)`). Do NOT run the GPU cells. Do not commit generated assignment CSVs
  (poc_output is gitignored anyway).
- Out of scope: the final table (ticket 03); any module change; merged condition;
  multi-view rescoring; running the 6 runs.

## Answer
