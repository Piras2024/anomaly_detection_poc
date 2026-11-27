> [2026-11-27] Superseded by .scratch/anelli-regions-night-config/spec.md: the region set is now anello_esterno/anello_interno/anelli (faccia and bordino retired), and the regional notebook rescores the night's c6 / c4g1696 banks.

# 03: project_masks — map-grid projection with the approved bleed rule

**What to build:** projection of the native-resolution region masks onto the
model's map grid for masked PatchCore aggregation: `project_masks(…,
input_size, sigma)` computes masks directly on the map grid with scaled
parameters (scale = input_size / native crop width; the 1696→448 non-integer
case), satellite disks at scaled centers/radius with the margin plus bleed
dilation of at least twice sigma (so the map's gaussian never leaks hole-edge
values into the aggregation), and nearest sampling of the native bordino mask
onto the map grid. Same geometry in, same geometry out as the baseline uses —
so the regional study's §4 masks become a call instead of in-notebook numpy.

**Blocked by:** 01 (region_masks — the projected masks are the native ones
re-gridded).

**Status:** resolved

- [ ] Projection onto a non-integer ratio grid (the 1696→448 case) lands where
      geometry says: a disc centered at native (cx, cy) projects to the
      scaled center on the map grid (asserted on synthetic geometry, no
      `[::k]` slicing anywhere)
- [ ] Bleed dilation is at least twice sigma: a hole edge's smoothed value
      stays outside the projected exclusion disk
- [ ] Bordino reaches the map grid by nearest sampling of the native mask
      (scaled-parameter recomputation is not required for it)
- [ ] Ring and satellite geometry scale with input_size (one knob changes the
      grid, the geometry follows)
- [ ] Synthetic-piece tests assert the above through the function's interface
      (CPU, no dataset, no real images)

## Answer

Implemented on `pb/03-project-masks` (commit f856981, merged to integration
branch `pixel-baseline`). `project_masks(masks, row, img, input_size, sigma,
…)`: re-derives the geometry directly on the map grid with scaled parameters
(scale s = input_size/native width; ring about the scaled center, satellite
disks `(r_hole + margin)·s + bleed 2·sigma`, exclusion applied to every
region) and projects bordino by exact nearest sampling of the native mask
(`[(yy/s).astype(int), (xx/s).astype(int)]`, per regional spec §4.7). No
`[::k]` slicing in the projection. Tests: `tests/test_project_masks.py` (4
synthetic CPU tests at the real 1696→448 ratio: scaled-center/ring-boundary
landing, smoothed hole-edge value excluded by the ≥2σ bleed, bordino
pixel-exact against the spec formula, geometry follows input_size).
