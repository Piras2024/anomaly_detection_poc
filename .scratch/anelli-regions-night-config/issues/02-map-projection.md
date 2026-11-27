# 02: projection — both rings geometric on the map grid

**Status:** ready-for-agent

**What to build:** the projection change of the spec (`.scratch/anelli-regions-night-config/spec.md`, §Implementation Decisions "Deletions (module)" last bullet + "Region set (module)") in `pixel_baseline.project_masks`, plus its test file rewrite.

With the bordino gone (ticket 01), the nearest-sampling path loses its only customer: `project_masks` drops the native-masks argument and recomputes **all three** masks geometrically on the map grid, like the outer ring does today:

- new signature: `project_masks(row, img, input_size, sigma, r_in=0.85, r_out=1.06, h_in=0.21, h_out=0.27, sat_margin_px=16, hole_gray_max=80, fallback_radius=730.0, downscale=4, bleed_sigma=2.0)` — i.e. drop the first `masks` parameter, add `h_in`/`h_out`;
- `anello_esterno`: the ring recomputed about the scaled piece center (as today);
- `anello_interno`: the band recomputed the same way with `h_in`/`h_out`;
- `satellite`: unchanged — one disk per detected hole, scaled center/radius + margin + the `bleed_sigma · sigma` bleed (≥ 2σ rule untouched);
- satellite exclusion applied to every region mask, as natively;
- docstring updated (no bordino, no nearest sampling, both rings geometric).

**Blocked by:** 01 (same file; consumes the three-mask world).

**Worktree/branch protocol:** see ticket `01-region-set.md` — branch `an/02-map-projection` off `anelli-regions-night-config` in worktree `.worktrees/an-02`; TDD skill; full suite green via `/home/matteopiras/miniconda3/envs/anomaly-poc/bin/python tests/mini_pytest.py tests`; merge the integration tip into your branch before reporting.

**Tests** (rewrite `tests/test_project_masks.py`; same black-box synthetic style, oracle geometry, no real images):

- [ ] the projected dict has exactly the keys `anello_esterno`, `anello_interno`, `satellite`, shaped `(input_size, input_size)`, bool
- [ ] both rings' bounds land where geometry says on the non-integer 1696→448 scaling (existing cardinal-ray helper): flips at 0.85/1.06 r·s and at 0.21/0.27 r·s
- [ ] the same at input size 768 (the c6 shape: 1696→768, also non-integer)
- [ ] satellite bleed rule intact: smoothed hole-edge values stay excluded ~2σ past the scaled disk (existing bleed test adapted, unchanged rule)
- [ ] the retired nearest-sampling path is gone: no test feeds a native mask dict; a `[::k]`-style disagreement cannot exist (both rings recomputed from geometry)
- [ ] a satellite hole inside the inner band is excluded from `anello_interno` on the map grid
