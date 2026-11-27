# 10: fuori i satelliti — solo le due bande geometriche

**Status:** claimed

**What to build:** third user amendment of 2026-11-27: the satellite machinery leaves the region system entirely. Measured justification: on 213 val-good forate the satellite exclusion disks (r_hole + 16 px) never intersect either band — 0/726 overlaps with [0.85, 1.06] r and [0.25, 0.34] r — the satellites are patches outside the ring masks, so the exclusion is score-neutral today and pure dead weight going forward. The rings alone define the scored geometry.

Touch exactly:

1. `pixel_baseline.py` — `region_masks` returns exactly `{"anello_esterno", "anello_interno"}`: drop the satellite key, the `~satellite` application, and now-dead parameters (`sat_margin_px`, `hole_gray_max`, `downscale`) plus the satellite-only helpers (`_satellite_holes`, `_disk_union`, `_satellite_disks` if unused elsewhere in the module); `project_masks` mirrors it (drop the satellite disks, the bleed rule and its `bleed_sigma`); module + function docstrings rewritten (the satellite exclusion retires: the rings are geometric and the satellites live outside them). Keep `framing` untouched (its hole detection serves rotation registration, a different concern). Check `med_diff_score`/`median_template` docstrings for satellite mentions.
2. `tests/test_region_masks.py` — drop the satellite tests; the dict key set is exactly the two rings; a dark satellite hole's pixels stay in whatever band they geometrically fall in (no exclusion anymore — pin it: a hole inside a band is NOT removed).
3. `tests/test_project_masks.py` — same: two-ring dict at both input sizes, bounds honored, no satellite/bleed tests left.
4. `tests/test_median_template_score.py` — the `anelli` oracle unaffected by satellites; drop satellite mentions.
5. `patchcore_regionale.ipynb` — `MASK_KW` loses `sat_margin_px`/`hole_gray_max` (the knobs assert enforces the new default set); mask-check figure: two masks only (colors/legend/suptitle updated, Italian); `LOCATIONS = ("anello_esterno", "anello_interno", "fuori")` — `argmax_location` over the two rings, else `fuori`; overlay contours lose the satellite red contour; intro markdown (cell 0) drops the satellite sentence. Json-script edits, no execution, no other cells.
6. `GLOSSARY.md` — the "Satellite holes" entry retires: replace with a short Retired note in style ("the exclusion retired 2026-11-27: the rings are geometric and the satellites live outside them — see .scratch/anelli-regions-night-config/spec.md").

**Blocked by:** ticket 09 (the [0.25, 0.34] band must be the integration tip before you branch — verify `MASK_KW`/defaults say 0.25/0.34 on your base).

**Worktree/branch protocol:** see ticket `01-region-set.md` — branch `an/10-drop-satellites` off `anelli-regions-night-config` in worktree `.worktrees/an-10`; TDD skill; full suite green via `/home/matteopiras/miniconda3/envs/anomaly-poc/bin/python tests/mini_pytest.py tests`; merge the integration tip into your branch before reporting; do NOT execute any notebook (user-reserved).

**Tests:**
- [ ] `region_masks` returns exactly `{anello_esterno, anello_interno}` (native), bounds at 0.85/1.06 and 0.25/0.34 r honored
- [ ] projected dict exactly the two rings at 448 and 768, bounds honored
- [ ] no exclusion: a dark hole inside a band stays in it
- [ ] retired knobs cannot come back: `sat_margin_px`/`hole_gray_max`/`bleed_sigma` raise TypeError
- [ ] notebook `MASK_KW` assert passes; whole suite 115/0
