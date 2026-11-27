> [2026-11-27] Superseded by .scratch/anelli-regions-night-config/spec.md: the region set is now anello_esterno/anello_interno/anelli (faccia and bordino retired), and the regional notebook rescores the night's c6 / c4g1696 banks.

# 02: Canonical median template + med_diff_score

**What to build:** the median-template diff scorer as module code: template
construction (per-pixel median over a seeded sample of 32 training-good rows,
excluding frame-clipped images, with a separate template per rotation state
when rotation is on, loaded through the existing aligned loader per the
prep-time rule) and `med_diff_score(img, med, mask, sigma)` — absolute
difference from the template, gaussian-smoothed, aggregated as the max under a
mask. The faccia / anello / bordi region variants come from composing the
scorer with the masks from ticket 01 (bordi = anello ∪ bordino). The variant
without the frame-clipped exclusion is retired: it is the buggy one and the
module must not offer it.

**Blocked by:** 01 (region_masks — the region variants and tests compose its
masks).

**Status:** resolved

- [ ] Template construction excludes frame-clipped rows from the seeded
      32-image sample (asserted on synthetic rows/images)
- [ ] Separate template per rotation state when rotation is on (rot=False and
      rot=True templates built independently through the aligned loader)
- [ ] `med_diff_score(img, med, mask, sigma)` returns the max of the smoothed
      absolute difference under the mask
- [ ] faccia / anello / bordi variants score through module code with the
      masks from ticket 01 (bordi = anello ∪ bordino)
- [ ] Synthetic-piece tests assert the above through the module's interface
      (CPU, no dataset, no real images)

## Answer

Implemented on `pb/02-median-template-score` (commit 85f55e1, merged to
integration branch `pixel-baseline`). `median_template(rows, root,
rotation=False, n_median=32, seed=42)`: seeded 32 train-good sample excluding
frame-clipped rows, one template per rotation state (rot=True through the
aligned loader; rot=False loads the raw stored crop, matching the canonical
notebook and the scoring-seam convention — routing rot=False through the warp
would mix frames). `med_diff_score(img, med, mask, sigma)`: max of the
gaussian-smoothed |img − med| under the mask. faccia/anello/bordi variants
compose `region_masks` masks. The no-exclusion template variant is not
offered by the module. Tests: `tests/test_median_template_score.py` (5
synthetic CPU tests, seeded-sample determinism, np.rot90 oracle for the
per-rotation templates). Accepted deviation from the spec's "three public
functions": `median_template` is a fourth public name — the canonical-template
decision needs a module home and the notebooks must call it; underscoring an
imported function was judged worse than the extra public surface.
