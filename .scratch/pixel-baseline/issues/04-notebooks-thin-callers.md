> [2026-11-27] Superseded by .scratch/anelli-regions-night-config/spec.md: the region set is now anello_esterno/anello_interno/anelli (faccia and bordino retired), and the regional notebook rescores the night's c6 / c4g1696 banks.

# 04: Notebooks become thin callers; drifted generations deleted

**What to build:** both notebooks stop owning baseline geometry: the baseline
notebook and the experiments notebook's baseline cells import region masks,
template construction, projection and scoring from `pixel_baseline` and call
them, instead of re-deriving numpy geometry in cells. The three drifted
generations are deleted so no notebook can resurrect a retired variant: the
dilate-all-components bordino cell in run_experiments.ipynb, the
no-exclusion median-template cell in run_experiments.ipynb, and any duplicated
constants (ring fractions, hole gray threshold, dilation, fallback radius
frozen per cell) — the module's named parameters are the only home left.
Historical numbers printed by older runs stay interpretable as
pre-canonicalization (a short note where the cells were, pointing at the
module). No new experimental results are computed.

**Blocked by:** 02 (template + scorer), 03 (projection) — the full module API
must exist before the callers are thinned.

**Status:** resolved

- [ ] Baseline notebook's geometry/scoring cells are thin: import + call into
      pixel_baseline; no in-notebook mask numpy, no per-cell magic constants
- [ ] run_experiments.ipynb baseline cells import from pixel_baseline; the
      dilate-all bordino variant and the no-exclusion template cell are gone
- [ ] The retired variants appear nowhere runnable (module, notebooks); a
      note marks pre-canonicalization numbers as historical
- [ ] The module's canonical defaults are the only copy of the constants
- [ ] Full test suite passes (module tests from tickets 01–03 unchanged)

## Answer

Implemented on `pb/04-notebooks-thin-callers` (commits ff81799 + review fixes
d5e7e43, merged to integration branch `pixel-baseline`). Both notebooks now
import `region_masks` / `median_template` / `med_diff_score` /
`region_variant_mask` from `pixel_baseline` and pass manifest rows; no
in-notebook mask numpy, no per-cell constants. The retired variants are gone
from runnable cells: run_experiments cells 20 (no-exclusion template) and 22
(dilate-all bordino) replaced by one-line historical notes marking
pre-canonicalization printed numbers as such. Structural check verified: no
baseline cell defines ring_mask/central_hole_mask/med_diff_score*/…; module
defaults are the only copy of the constants. Executed outputs in the committed
baseline_med_diff.ipynb were cleared (spec Out of Scope: no new experimental
results persisted; the user's local notebook untouched). Code-review fixes
folded in: shared `_piece_center`/`_disk_union` in the module, public
`region_variant_mask` retiring the per-notebook variant cascade, tests deduped
through `tests/pixel_testkit.py`. Suite green (36 passed).
