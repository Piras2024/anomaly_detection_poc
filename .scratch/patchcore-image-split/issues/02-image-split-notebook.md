# 02: the twin notebook — `patchcore_regionale_forate_image_split.ipynb`

**What to build:** the twin of the masked-fit forate notebook at the repo
root, identical to `patchcore_regionale_forate.ipynb` in knobs, designs,
masks, fit, rescoring, tables and overlay, with ONE experimental difference:
the good train/val split is redrawn per image (the ticket-01 seam) instead
of per tray, keeping today's exact sizes (473 train-good / 213 val-good).
As a POC operator I can run the twin and measure how much the tray
constraint shapes the operating point (spec: Solution, User Stories 1–23,
Implementation Decisions).

Build the notebook from the template's cells (all sources dumped to
`/tmp/kilo/patchcore-image-split/cell_00..32.md|py`; the template .ipynb is
92 MB of outputs — never read it wholesale, construct the twin's JSON from
the dumps and validate it parses), outputs cleared, same nbformat 4.5 /
metadata / style (flat-module imports, knobs on top).

The experimental changes, and nothing else:

- **Knobs cell**: add `SPLIT_SEED = 42` — one draw only, kept separate from
  the global `runner.set_seed(42)` so the split draw cannot silently shift
  fit determinism. Update the `OVERLAY_VARIANT` comment's section numbers
  ("overlay (sez. 9) e confound (sez. 8)" → the new numbering, sez. 8 / sez. 7).
- **§1, the single insertion point**: right after `framing.ensure` and
  BEFORE `intake.split_rows`, derive `val_frac = n_val_good_on_disk /
  n_good_on_disk` for the condition from the loaded (pre-draw) manifest —
  sizes pinned to today's on-disk split without hard-coded counts going
  stale — then `manifest = intake.resplit_good_per_image(manifest,
  CONDITION, SPLIT_SEED, val_frac)`, loudly asserting the draw kept the
  on-disk sizes (drawn val-good == on-disk val-good, 213; train-good 473).
  Everything downstream (buckets, fit, rescore, metrics, overlay) reads the
  overwritten split with no other change.
- **Audit CSV**: write `poc_output/split_assignments_image_seed{SPLIT_SEED}.csv`
  (rel_path → split, the condition's in-POC rows) — the `image_` infix is
  deliberate: the `split_assignments_seed*.csv` glob belongs to
  `split_consistency.ipynb`'s audit, which validates every such file against
  its own greedy draws and must not see this file.
- **§3 dropped**: the metric-level coherence check (threshold/auroc/recall
  vs the reference run) exits — different val pools cannot coincide. Its
  markdown + code cells go; `full_res` has no other consumers (verify).
  Loading the night bank + reference run STAYS in §1: the comparison and
  overlay sections use them.
- **Renumbering** §4→3, §5→4, §6→5, §7→6, §8→7, §9→8, §10→9 with every
  textual reference updated: "tabella §6"→§5 in the new §6/§7; "della
  §8"→§7 in the new §8; "ricalibrata a p95 in §6"/"da §6"→§5 in the new §9;
  "riparti dalla cella 10a"→9a; "stesso blocco a 4 pannelli di §8"→§7.
- **Header**: the night bank's role sentence updated (no longer "solo al
  controllo di coerenza di §3" — it serves the overlay/rescore-only
  comparison sections); one caveats line added ("i confronti vs la notte
  attraversano split diversi: la differenza include l'effetto split, non
  solo il metodo"); the writes note updated (framing cache + assignment
  CSV). Point the header's spec link at the twin's spec
  (`.scratch/patchcore-image-split/spec.md`).
- **Banner cell**: identify the twin (image-split draw) while keeping the
  aggregazioni/soglia line.

Frozen by spec: no `run_design`, no bank files in `poc_output/` (masked
banks stay in memory, same night recipe, only the training-set composition
changes); the night bank and reference run stay pinned by name in §1;
`prepare_dataset.py` and every other production module untouched (only
`intake.py` changes come from ticket 01). Writes to `poc_output/` limited
to the framing cache and the assignment CSV.

Validation (no GPU in this ticket): the twin's JSON parses (nbformat
validate or `jupyter nbconvert --to script` dry check), all 33 cells minus
the dropped §3 pair are present, no stale section references remain, and
the assignment-CSV name provably misses the `split_assignments_seed*.csv`
glob. The real evidence is the end-to-end run — ticket 04.

Context: spec `.scratch/patchcore-image-split/spec.md` (Solution,
Implementation Decisions, Further Notes); cell dumps
`/tmp/kilo/patchcore-image-split/`; the seam's contract from ticket 01's
`intake.py` (merged into the integration branch).

**Blocked by:** 01.

**Status:** ready-for-agent

- [ ] Twin notebook at repo root, outputs cleared, all template sections intact except §3
- [ ] `SPLIT_SEED = 42` knob, one draw, separate from `runner.set_seed`
- [ ] Insertion point after `framing.ensure`, before `intake.split_rows`; val_frac derived from the on-disk split; sizes loudly pinned (473/213)
- [ ] Audit CSV `split_assignments_image_seed42.csv`, misses the split-consistency glob
- [ ] Renumbering + all textual references updated; header/banner/caveats per spec
- [ ] Notebook JSON valid; no other deltas vs the template
