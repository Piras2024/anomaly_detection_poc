# 04: Notebooks become thin callers of the prep seam

**What to build:** both notebooks stop owning image prep: their hand-written crop helpers
are deleted and their cells call the prep seam directly. The experiments notebook's
baseline cells drop the `load_crop` helper that hardcodes the frame dimensions (and would
crash on the NaN sentinel) — its cells call `load_frame(path, row, …)`. The baseline
notebook drops its `load_crop(row, rotation=…)` wrapper — its cells call the seam with
the rotation flag explicit. A notebook author's prep is visible in one line with explicit
crop/rotation flags; a framing fix lands once and applies to the notebooks with the next
run. No cell decodes, warps, crops or resizes by hand; the normalization/median/scoring
tails stay in the cells (only they know their output format). The notebooks' module-role
tables mention the prep module where they enumerate the flat modules.

**Blocked by:** 01 (preprocessing module).

**Status:** resolved

- [x] run_experiments.ipynb: crop helper deleted; baseline cells call `load_frame`;
      module table updated; no cell hardcodes frame dimensions or re-derives the crop
- [x] baseline_med_diff.ipynb: crop helper (incl. the rotation wrapper) deleted; cells
      call `load_frame` with the rotation flag explicit
- [x] No behavioral drift: the cells' score computations (median, gaussian diff, ring/
      bordi masks) unchanged — only the frame-loading lines moved to the seam
- [x] Both notebooks parse as valid JSON with executed-order cell numbering intact
      (sanity check, e.g. `json.load` + `nbformat.validate` if available)

## Comments

- Context: spec `.scratch/preprocessing/spec.md` (User Stories 4–5, Implementation
  Decisions); ticket 01 for the seam's semantics; the notebooks live on the
  `pixel-baseline` integration branch (this spec's integration branch is based on it).
  The experiments notebook's baseline cells and the baseline notebook's data cell carry
  the helpers; `pixel_baseline.py` already owns template/mask/score logic (ticket 03
  switches its loader — do not touch that module here).
- Runtime: notebooks are edited as JSON/text; no notebook execution is required (the
  dataset tree is absent) — validate structure instead of running cells.

## Comments

- Resolved (implementer, ticket 04): both notebooks call the prep seam — run_experiments.ipynb (module table row for preprocessing.py, `import preprocessing`, load_crop helper deleted, baseline cell calls `preprocessing.load_frame(ROOT_ / row.rel_path, row, rotation=False, crop=True)`) and baseline_med_diff.ipynb (`import preprocessing`, rotation wrapper deleted, mask cell calls `preprocessing.load_frame(ROOT / row.rel_path, row, rotation=rotation, crop=True)`). Leftover scan clean (no load_crop, no hardcoded frame dims, no load_gray); median/mask/score tails and stored outputs byte-identical; notebooks not executed (no dataset tree) — JSON validity verified.
