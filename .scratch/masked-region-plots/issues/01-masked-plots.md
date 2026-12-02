# 01: masked figures in `plots.py` (mask panel, family distributions, overlays)

**What to build:** the three figure blocks the masked notebooks re-define in every
generation, as figure builders in `plots.py` following the module's charter
(build and return figures; the caller shows/saves):

- `plots.heat_overlay(img, m01, alpha=0.45) -> np.ndarray` — the pure blend:
  (1 − alpha) · image/255 + alpha · inferno(m01 clipped to 0-1), grayscale
  promoted to RGB. Array in, array out, no figure.
- `plots.region_masks_panel(rows, map_masks, native_crop, title, *, colors=None,
  ncol=4, ds=4)` — the `show_masks` twin: fill + contour of the projected masks,
  per-panel label with the ⚠ warning for empty `anelli` mask or non-square crop,
  legend, suptitle. `map_masks`/`native_crop` are caller-supplied callables
  (row → mask dict with "square_crop" / row → native image) — the library never
  receives geometry knobs (`MASK_KW`, `POC`, `CFG`). Default colors are the
  study's (anello_esterno yellow, anello_interno green).
- `plots.family_score_distributions(labeled_results, defects, fpr_target)` — the
  §6 grid twin: one panel per (label × defect), density-normalized val-good vs
  defect histograms, dashed `evaluation.threshold`, F1 in the title computed via
  `evaluation.family_f1` (one definition) plus the empirical recall.
- `plots.overlay_panels(recs, map_masks, native_crop, annotate, *, zoom_px, ds=4,
  contour_color="c")` — the `show_overlays` twin: the 4-panel block per image
  (full view, inferno overlay normalized per-image, full-resolution zoom around
  the in-mask max, overlay in the zoom; mask contour, zoom rectangle, `x` on the
  raw max). `recs` are `scoring.score_rows` records; `annotate(record) -> str`
  supplies the title lines (score, ALLARME/ok flag, bank, variant) — the library
  knows nothing about variants or banks.

All six root notebooks switch to the imports and delete the inline `show_masks`,
family grid and `heat_overlay`/`show_overlays` definitions (the historical
`show_overlays_nm`/`show_overlays_ro` variants stay put — out of scope).
`native_crop`/`map_masks` stay in the kernels and are passed as callables.

Tests: `tests/test_masked_plots.py` — `heat_overlay` as exact array arithmetic
(grayscale→RGB promotion, blend at known alpha, m01 clipping); the three builders
smoke-tested under the Agg backend on synthetic frames with fake callables
(figure returned, expected panel count, warning path exercised). Prior art:
none for figures (plots are docstring-contracted); keep to spec-observable
points, no snapshots.

Frozen by spec: `score_distributions`, `contact_sheet`, all other `plots.py`
functions, `evaluation.py`, `scoring.py`, `pixel_baseline.py`, `patchcore.py`.

Context: spec `.scratch/masked-region-plots/spec.md`; dependency
`.scratch/operating-metrics/issues/01-operating-metrics.md` (the family grid
imports `evaluation.family_f1`); prior art `plots.py`
(`score_distributions` — same labeled_results frame convention).

Full suite green via
`/home/matteopiras/miniconda3/envs/anomaly-poc/bin/python tests/mini_pytest.py tests`.

**Blocked by:** `.scratch/operating-metrics/issues/01-operating-metrics.md`
(the per-family grid calls `evaluation.family_f1`).

**Status:** ready-for-agent

- [ ] `plots.heat_overlay`, `plots.region_masks_panel`, `plots.family_score_distributions`, `plots.overlay_panels` — import-safe, backend untouched, no geometry knobs cross the boundary
- [ ] `tests/test_masked_plots.py`: blend arithmetic exact + builders smoke-tested under Agg
- [ ] All six root notebooks import the builders; inline `show_masks`/family grid/`heat_overlay`/`show_overlays` deleted (historic variants untouched)
- [ ] Full suite green on CPU
