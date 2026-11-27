# 09: seconda ricalibrazione — anello_interno = [1.00, 1.36] × il bordo del foro

**Status:** resolved

**What to build:** second user amendment of 2026-11-27 (mask-check gate): the [0.94, 1.06] ×-edge band sits on the hole's chamfer and reads worse than the original — the bave crown lives further out. New canonical band: **`h_in = 0.25`, `h_out = 0.34`** = **[1.00, 1.36] × the measured hole edge (0.250 r)**: entirely on the rim surface, covering the drilling-bave crown with margin. Spec amendment appended under `## Comments`.

Touch exactly:

1. `pixel_baseline.py` — canonical defaults `h_in=0.25`, `h_out=0.34` in **both** `region_masks` and `project_masks`; docstrings updated to the "[1.00, 1.36] × the measured hole edge at ≈ 0.25 r, entirely on the rim surface" wording.
2. `tests/test_region_masks.py` — inner-band flips move to 0.25 r / 0.34 r (∓4 px probes); in-band probe ≈ 0.28 r; the satellite-hole-inside-the-band test re-placed inside the new band (e.g. centroid ≈ 0.28 r — still within the [0.2R, 0.9R] satellite filter); NaN-bbox mid-band probe re-derived; the center-content (bordino-bait) halo must still not reach the band's inner edge (0.25 r = 75 px at r=300 — holds).
3. `tests/test_project_masks.py` — same bound updates at both input sizes (scaled probes re-derived).
4. `tests/test_median_template_score.py` — the inner-defect spot at ≈ 0.24 r is now OUTSIDE the band: move it mid-band (≈ 0.28–0.29 r), re-derive the exact-plateau oracle by TDD (band 75–102 px at r=300 easily contains a 12 px spot at 0.29 r = 87 px).
5. `patchcore_regionale.ipynb` — `MASK_KW`: `h_in=0.25, h_out=0.34`; **and** the intro markdown cell (cell 0): the band description becomes "0.25–0.34 r = [1.00, 1.36] × il bordo del foro misurato ≈ 0.25 r" (replace the current 0.235–0.265 wording — prose must move with the knobs this time). Json-script edit, no execution, no other cells.
6. `GLOSSARY.md` — `anello_interno` entry: "0.235–0.265 … [0.94, 1.06]" → "0.25–0.34 × the piece radius ([1.00, 1.36] × the central-hole edge at ≈ 0.25 r), the crown of surface around the hole where drilling bave appear".

**Blocked by:** none (tickets 01–08 resolved).

**Worktree/branch protocol:** see ticket `01-region-set.md` — branch `an/09-band-recalibration-2` off `anelli-regions-night-config` in worktree `.worktrees/an-09`; TDD skill for the test files; full suite green via `/home/matteopiras/miniconda3/envs/anomaly-poc/bin/python tests/mini_pytest.py tests` (115/0 baseline); merge the integration tip into your branch before reporting; do NOT execute any notebook (user-reserved).

**Tests:**
- [ ] inner-band flips honored at 0.25 r / 0.34 r (∓4 px) about the piece center, native and projected (448 + 768)
- [ ] a satellite hole inside the new band still excluded from `anello_interno`; the mirrored point stays in
- [ ] median-template `anelli` oracle exact with the spot mid-band
- [ ] notebook `MASK_KW` assert passes and the intro prose carries the new constants; whole suite 115/0

## Answer

**Branch:** `an/09-band-recalibration-2` (worktree `.worktrees/an-09`), merged
`anelli-regions-night-config` in (auto-merge, no conflicts; the tip had moved to
38c56ad mid-flight — landed the main checkout's pending notebook/spec edits —
and the merge kept the new 0.25–0.34 wording on both edited lines).

**Commits:**
- `f0da942` claim ticket 09
- `cfbba96` tests first (red 7/115), then `pixel_baseline.py` defaults
  `h_in=0.25, h_out=0.34` in both `region_masks` and `project_masks` + docstrings
  ("[1.00, 1.36] × the measured hole edge at ≈ 0.25 r, entirely on the rim surface")
- `0be7ffd` notebook: `MASK_KW` `h_in=0.25, h_out=0.34` + intro cell 0 band wording
  "0.25–0.34 r = [1.00, 1.36] × il bordo del foro misurato ≈ 0.25 r" (json-script
  edit, exactly 2 source lines, no execution, outputs untouched)
- `2a3436f` GLOSSARY `anello_interno` → 0.25–0.34 r, the crown of surface around
  the hole where drilling bave appear
- `ec7a12b` merge of `anelli-regions-night-config`

**Red→green evidence:** moving the bound tests to 0.25 r / 0.34 r against the old
defaults: 108 passed / **7 failed** (`test_inner_ring_bounds_honored…`,
`test_satellite_exclusion_applied_to_every_region`,
`test_nan_bbox_builds_both_rings_on_the_fallback_radius`,
`test_region_variants_score_through_region_masks`,
`test_both_rings_flip_at_the_geometry_radii_on_1696_to_448`,
`test_both_rings_flip_at_the_geometry_radii_on_1696_to_768`,
`test_satellite_hole_inside_the_inner_band_is_excluded_from_it`). After flipping
the module defaults: **115 passed / 0 failed**, re-confirmed after the merge.

**Oracle choices:**
- flip probes ∓4 px at 75/102 px (r = 300) native; at 0.25·r·s / 0.34·r·s ∓2 map px
  on all four cardinal rays at 448 and 768; NaN-bbox flips at 182/248 px (730 fallback),
  mid-band probe 215 px.
- satellite-in-band hole moved 0.24 r → 0.28 r (native + projected, centroid inside
  the [0.2R, 0.9R] filter); mirrored point at 0.28 r stays in.
- median-template spot moved 0.24 r → 0.29 r (87 px, disc radius 12): kernel
  half-diagonal 11.3 px at sigma 2 keeps the plateau exact (79–95 px ⊂ [75, 102]);
  exact-plateau oracle 90.0 re-derived by TDD, unchanged arithmetic.

**Deviation (one, flagged):** the ticket's bordino-bait note ("halo must still not
reach the band's inner edge — holds") missed the real mechanism: the old full-width
bar (x 0–420) is itself detected as a satellite hole (centroid ≈ 0.48 r, inside the
[0.2R, 0.9R] filter), and its exclusion disk grazed the new band's outer edge
(disk near-edge ≈ 96 px < 102 px) — `test_content_cannot_drag_the_rings` failed on
the merged masks even with pure-geometry rings. Reshaped the bait to a center stub
(420–500, 395–405) that still crosses the band's inner edge (bait px rr ≈ 77.6)
while its centroid (~0.147 r) stays under the satellite filter, so no exclusion disk
appears and the test still isolates the rings' content-freedom. Satellite machinery
itself untouched.
