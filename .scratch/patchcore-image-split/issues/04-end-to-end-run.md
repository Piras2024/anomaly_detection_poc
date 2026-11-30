# 04: end-to-end run of the twin — the real evidence

**What to build:** the twin notebook executed top to bottom on this
machine, so the rerun itself is the evidence (spec Testing Decisions
"Verifica di esecuzione end-to-end": no GPU tests — the run IS the
verification). As a POC operator I can open the executed notebook and see
the cleared-outputs rerun replaced by fresh numbers with every loud assert
green.

Run it with the study's environment
(`/home/matteopiras/miniconda3/envs/anomaly-poc/bin/python`, CUDA available
on this box — check `torch.cuda.is_available()` first) via
`jupyter nbconvert --to notebook --execute` or `jupyter execute`, in-place
or to the canonical path so the committed artifact keeps cleared outputs —
the committed notebook stays output-free; execution evidence is the saved
executed copy OUTSIDE the repo (e.g. `/tmp/kilo/patchcore-image-split/`) —
per User Story 18 the committed file starts with cleared outputs.

What the run must show (all loud, from the spec):

- The seam's asserts pass on the real manifest (forate good count 686
  pinned; sizes conserved 473/213; the notebook's drawn-vs-on-disk assert
  green).
- The audit CSV `poc_output/split_assignments_image_seed42.csv` written
  (rel_path → split, the condition's in-POC rows) and NOTHING else new in
  `poc_output/` beyond the framing cache.
- No scrap in val; gray passes through; the masked banks fit in memory on
  the new train-good composition; the Operating threshold calibrates at the
  5% FPR quantile on the new val-good pool; tables and overlays render
  with the reference-run comparisons (caveats visible).
- The run writes no bank files, no run dirs; `split_consistency.ipynb`'s
  audit glob untouched (`split_assignments_seed*.csv` set unchanged).

This is a long GPU job (each masked fit ≈ a quarter of a night full fit,
two sizes). Start it in the background with a generous timeout; if the box
cannot finish in reasonable time, stop cleanly, report elapsed vs expected,
and leave the run to the operator — do not weaken asserts to make it pass.

Context: spec `.scratch/patchcore-image-split/spec.md` (Solution,
Testing Decisions); the twin from ticket 02 (merged into the integration
branch); night artifacts under `poc_output/` (banks, runs,
night_20261130_004126_summary.csv).

**Blocked by:** 02.

**Status:** ready-for-agent

- [ ] Twin executed end to end on GPU without assert failures
- [ ] Audit CSV written; no extra poc_output writes; glob untouched
- [ ] Committed notebook still has cleared outputs
- [ ] Executed evidence saved outside the repo (or operator handoff reported)
