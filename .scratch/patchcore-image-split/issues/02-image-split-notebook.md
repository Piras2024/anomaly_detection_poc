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

**Status:** resolved

- [x] Twin notebook at repo root, outputs cleared, all template sections intact except §3
- [x] `SPLIT_SEED = 42` knob, one draw, separate from `runner.set_seed`
- [x] Insertion point after `framing.ensure`, before `intake.split_rows`; val_frac derived from the on-disk split; sizes loudly pinned (473/213)
- [x] Audit CSV `split_assignments_image_seed42.csv`, misses the split-consistency glob
- [x] Renumbering + all textual references updated; header/banner/caveats per spec
- [x] Notebook JSON valid; no other deltas vs the template

## Answer

Built `patchcore_regionale_forate_image_split.ipynb` at the repo root of
`pcis/02-image-split-notebook` (commit 73aa397, on top of ticket 01's
integration tip 213450c; `git merge patchcore-image-split` → "Already up to
date"). 31 cells = 33 template − §3's markdown+code pair; template metadata,
nbformat 4.5 and cell ids kept; every code cell `execution_count: null`,
`outputs: []`; file 63 KB (template 92 MB of outputs).

Changed cells (19 of 31; all others byte-identical to the faithful dumps,
verified cell-by-cell against `/tmp/kilo/patchcore-image-split/cell_*`):

- **00 header**: spec link → `.scratch/patchcore-image-split/spec.md`; night
  bank sentence rewritten (baseline ufficiale, caricato in §1, serves the
  non-masked/rescore-only comparison sections — no more "solo … §3"); new
  `**Caveats:**` line (i confronti vs la notte attraversano split diversi);
  writes note now lists the assignment CSV next to the framing cache.
- **01 banner**: `nb forate image-split … · split good per-immagine
  (SPLIT_SEED) ·` before the untouched aggregazioni/soglia line.
- **03 knobs**: `SPLIT_SEED = 42` added (comment: un solo draw, separato da
  `runner.set_seed`); "nessun riferimento §3" → "nessun run di riferimento";
  overlay/confound comment → sez. 8 / sez. 7.
- **04 §1 md**: retitled "Framing, split per-immagine e bank della notte";
  describes the per-image draw + on-disk-derived val_frac; night bank serves
  the comparison sections.
- **05 §1 code** (the single insertion point): between `framing.ensure` and
  `intake.split_rows` — derive `n_good_disk`/`n_val_disk` from the loaded
  pre-draw manifest, `manifest = intake.resplit_good_per_image(manifest,
  CONDITION, SPLIT_SEED, n_val_disk / n_good_disk)`, loud assert drawn
  val-good/train-good == on-disk sizes (naming both, 213/473 today), print,
  then audit CSV `poc_output/split_assignments_image_seed{SPLIT_SEED}.csv`
  (rel_path → split, the condition's in-POC rows, sole `to_csv` in the twin).
- **11/13/16/18/21/24/27 md**: headings renumbered §4→3 … §10→9.
- **19/22/29 py + 24/25/27/31 md+py + 26/31/32 py**: every textual reference
  rewritten — "tabella §6"→§5 (×3), "della §8"/"la §8"/"di §8"→§7 (×5),
  "ricalibrata a p95 in §6"/"da §6"/"di §6"→§5 (×5), "già usata in §3"→§8,
  labels 9a/9b→8a/8b, 10·overlay→9·overlay, "riparti dalla cella 10a"→9a and
  "cella 9a"→8a.

Validation (all from `anomaly-poc` python, no GPU, notebook not executed):
`nbformat.read` + `nbformat.validate` → ok; cell count 31; metadata/nbformat
identical to template; differs-from-template cells exactly the 19 edited;
zero stale refs ("§3", "§4", "§6", "della §8", "tabella §6", "sez. 9",
"## 10.", "full_res", "cella 10a", old headings); `full_res` absent;
`P('split_assignments_image_seed42.csv').match('split_assignments_seed*.csv')`
→ False while `split_consistency.ipynb` still globs
`OUT.glob("split_assignments_seed*.csv")`; all 21 code cells `ast.parse`
clean (magics stripped). Write sites in the twin: framing cache (template) +
the one assignment `to_csv`. No `poc_output/` writes performed in this
ticket; end-to-end run is ticket 04.
