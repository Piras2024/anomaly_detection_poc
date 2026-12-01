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

- The seam's asserts pass on the real manifest (forate good count 664
  pinned — re-pin post fp/fn pass; sizes conserved 473/191; the notebook's
  drawn-vs-on-disk assert green).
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

**Status:** ready-for-human — OPERATOR HANDOFF (2026-11-30 ~18:00): run blocked by a
concurrent fp/fn reclassification pass mutating `dataset/` + `poc_output/manifest.csv`
in the main checkout; see evidence below. GPU healthy and free throughout; asserts not
weakened, notebook untouched. **Sbloccato 2026-11-30 ~23:15 (opzione 1): re-pin
eseguito sui conti settled (664/191/473, non_forate 926), suite verde — il notebook è
rilanciabile con il comando in fondo.**

- [ ] Twin executed end to end on GPU without assert failures — **NOT DONE: operator handoff** (3 attempts died in cell 5, before any GPU work; the seam pin did its job, see below)
- [ ] Audit CSV written; no extra poc_output writes; glob untouched — **NOT DONE: run never reached the audit write**
- [ ] Committed notebook still has cleared outputs — **OK: never modified** (nbconvert errored before writing; `git status` clean)
- [ ] Executed evidence saved outside the repo (or operator handoff reported) — **OPERATOR HANDOFF reported** (logs: `/tmp/kilo/patchcore-image-split/nbconvert_run.log`)

## Handoff evidence (2026-11-30)

Setup verified correct: worktree `pcis-04`, ROOT resolves to the worktree
(`runner.find_root()` from cwd, `dataset` symlink), CUDA on (RTX 3080 Ti, idle),
kernel `anomaly-poc` pinned via `--ExecutePreprocessor.kernel_name` (the env's
`python3` kernelspec uses bare `python` → base conda → no tqdm: attempt 1 failed
there, env resolution only, not a study issue).

- **Attempt 2** (pinned kernel) died on the seam's own loud assert — the pin fired
  correctly: `AssertionError: per-image resplit good count for forate: observed 661,
  expected 686`. Cause: an fp/fn reclassification pass rewrote
  `poc_output/manifest.csv` (+ framing.csv 17:32, crop_rects.json 17:38) in the main
  checkout AFTER the night run (00:41–04:00) and after the pins were authored — the
  pass moved files between `forate/validation/good/` and `forate/borderline/`
  (forate in-POC good 686 → 661, val-good 213 → 188; train stays 473).
- **Attempt 3** (pre-pass state via own copies of `manifest.csv.bak_fpfn_20261130` +
  matching framing cache — all pinned numbers verified there: 686/213/473, framing
  cache hit, rot backfill complete) died on `FileNotFoundError` for a pre-pass path:
  the files physically moved, in BOTH directions, and the tree was still hot.
- **Live mutation measured**: newest forate file mtime 17:55:31 vs clock 17:56:12;
  kernel pid 2434857 (cwd = main checkout, up since 15:07, ~114% CPU). Current
  manifest (17:32) is itself inconsistent with disk: 3 of 880 forate in-POC rows
  missing on disk at 17:56. File count stable (880) only because moves swap in/out.
- No duplicate basenames, and at snapshot time every pinned-manifest path resolved —
  but a multi-hour GPU run over a mutating tree cannot produce trustworthy evidence,
  so the run was stopped cleanly instead of hacking a shadow view.

**Unblock options (operator decision):**
1. Let the fp/fn pass settle, then re-pin the study to the post-pass counts
   (forate good 661, val-good 188, train-good 473): touches `intake.RESPLIT_GOOD_COUNTS`,
   spec numbers (686/213), this ticket's checklist, and the reference-run caveats
   (night banks/runs/metrics were built on the 686 state).
2. Quiesce/revert the fp/fn pass to the pinned state (`.bak_fpfn_20261130` manifest +
   framing backups, `verify_restore.py` pattern), then rerun this ticket as written.

**RISOLTO — opzione 1 eseguita (2026-11-30 ~23:15, operatore):** re-pin allo stato
post-pass, con i numeri **settled** (la pass aveva ancora mosso 3 righe val dopo il
censimento delle 17:32: forate 661 → 664; lo stato finale è quello sotto).

- Stato post-pass verificato (census 2026-11-30 ~23:14, stabile dal manifest 18:16,
  ~5h): forate good in-POC **664** (train 473 / val 191), non_forate good in-POC
  **926** (train 601 / val 325); scrap invariati (177 / 125); borderline/gray 39 / 61
  (= le good demozze: solo righe val, entrambe le condizioni). Coerenza disco:
  0 rel_path mancanti su 2005 righe, 0 duplicati. La pass ha demozzo solo good **val**
  (forate 213 → 191, non_forate 362 → 325; train intatto 473 / 601).
- File re-pinnati: `intake.RESPLIT_GOOD_COUNTS` = {"forate": 664, "non_forate": 926}
  (+ nota di re-pin nel commento, docstring "(today 191/664)"); fixture replica dei
  due test gemelli risistemate (tray val forate 191, N_I 202, gray 39/61;
  `VAL_FRAC = 191/664`; size conservation 473/191; off-spec assert "665"); le
  aspettative greedy derivate a mano sono risultate **invariate** (stesso ordine di
  visita dei tray: forate seed 1→F_D, 2→F_B, 42→AR; distinct_resplits [1,2,5] e
  [1,3,4]; solo il target nel commento 137 → 132); spec aggiornata (473/191,
  ~29%, val_frac ≈ 0.2877) con nota di re-pin e caveat sui reference artifacts.
- Suite: **352 passed, 2 failed** — i due fallimenti sono i pre-esistenti
  `test_night_block_filter` / `test_night_merged_sweep` (block structure di
  night_run, documentati nel ticket 01 di split-consistency come non
  riproducentisi nei worktree; nessuna relazione con i pin).
- Caveat attivo: i bank/run/metriche notturni di riferimento
  (`night_20261130_004126`) restano nello stato **pre-pass** (686/213) — i confronti
  del gemello attraversano ora sia split diversi sia il re-pin.

Staged in the worktree (all gitignored): `poc_output/` holds own copies of manifest.csv
+ framing.csv (pre-pass bak state) and crop_rects.json; `dataset` symlink → main tree.
Rerun command: `jupyter nbconvert --to notebook --execute --inplace
patchcore_regionale_forate_image_split.ipynb --ExecutePreprocessor.timeout=-1
--ExecutePreprocessor.kernel_name=anomaly-poc` from the worktree root.

- [ ] Twin executed end to end on GPU without assert failures
- [ ] Audit CSV written; no extra poc_output writes; glob untouched
- [ ] Committed notebook still has cleared outputs
- [ ] Executed evidence saved outside the repo (or operator handoff reported)
