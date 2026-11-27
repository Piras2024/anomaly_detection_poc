> [2026-11-27] Superseded by .scratch/anelli-regions-night-config/spec.md: the region set is now anello_esterno/anello_interno/anelli (faccia and bordino retired), and the regional notebook rescores the night's c6 / c4g1696 banks.

# 01: region_masks — native per-image region geometry

**What to build:** one function call per image that returns the region masks the
study speaks — faccia (inner disc), anello (ring between the inner and outer
radius fractions), bordino (dark component containing the crop center, dilated;
fallback: the component nearest the center when the center misses), and the
satellite exclusion disks (detected holes plus margin) — built from the framing
measurements (bbox columns, `framing.hole_centroids` on the downscaled frame) on
the prep-time-rule frame. Every knob is a named parameter (ring fractions,
hole gray threshold, hole dilation, satellite margin, fallback radius); the
fallback radius is the recorded ~730 value as an explicit parameter, never
derived from the framing cache at runtime. A NaN bbox falls back to the
recorded radius. Nothing outside the module changes; nothing imports it yet
except tests.

**Blocked by:** None (can start immediately).

**Status:** resolved

- [ ] `region_masks` returns faccia, anello, bordino and satellite-exclusion
      masks for one image from its manifest row (+ the decoded frame it needs),
      as one call
- [ ] Ring bounds honored: faccia inside R_IN·r, anello between R_IN·r and
      R_OUT·r, per-image radius from bbox_d
- [ ] Satellite exclusion disks cover each detected hole plus the margin;
      no holes detected → no exclusion, no crash
- [ ] Bordino is the dilated dark component containing the crop center;
      fallback picks the component nearest the center when the center misses;
      unclamped by the ring (the dilate-all-components variant is NOT built)
- [ ] NaN bbox_d → fallback radius parameter (~730), mask still built
- [ ] Ring fractions, hole gray threshold, hole dilation, satellite margin,
      fallback radius are all named parameters with the canonical defaults
- [ ] Synthetic-piece tests (bright disc + dark satellite holes at the expected
      radius on a background; CPU, no dataset, no real images) assert all of
      the above through the function's interface

## Answer

Implemented on `pb/01-region-masks` (commit 671085e, merged fast-forward to
integration branch `pixel-baseline`). `pixel_baseline.region_masks(row, img, …)`
returns `{"faccia", "anello", "bordino", "satellite"}` for one image from its
manifest row: ring bounds 0.85r/1.06r about the bbox center translated into
crop coords, satellite exclusion disks per detected hole (equivalent-area
radius via `framing.hole_centroids`) + 16 px margin, bordino = dark component
containing the crop center (nearest-centroid fallback), dilated 30, unclamped
by the ring; NaN `bbox_d` → explicit `fallback_radius=730.0`. All knobs named
parameters with canonical defaults. Tests: `tests/test_region_masks.py`
(synthetic pieces, CPU, black-box). All seven acceptance criteria met.
