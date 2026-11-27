# 02: projection — both rings geometric on the map grid

**Status:** resolved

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

## Answer

- **Branch:** `an/02-map-projection` (worktree `.worktrees/an-02`), head `b98c804` (merge of integration tip; code commits `5a055ea` implementation, `c49e337` test rewrite, claim `7ff0c51`). `git merge anelli-regions-night-config` auto-merged cleanly — no conflicts; ticket 03's landed `region_variant_mask`/module-docstring changes and my `project_masks`/module-docstring changes compose (merged reading of both in the docstring). Branch left checked out.
- **What changed** (`pixel_baseline.py` — `project_masks` + its docstring + the module docstring's public-surface bullet only):
  - New signature: `project_masks(row, img, input_size, sigma, r_in=0.85, r_out=1.06, h_in=0.21, h_out=0.27, sat_margin_px=16, hole_gray_max=80, fallback_radius=730.0, downscale=4, bleed_sigma=2.0)` — the first `masks` parameter is dropped, `h_in`/`h_out` added after `r_in`/`r_out`. No native mask dict is ever passed in.
  - `anello_esterno` recomputed geometrically about the scaled piece center (as before); `anello_interno` recomputed the same way at `h_in·r ≤ rr ≤ h_out·r`; `satellite` unchanged (scaled center/radius + margin + the `bleed_sigma·sigma` bleed, ≥ 2σ rule untouched); satellite exclusion applied to every region mask, as natively. The nearest-sampling path (`ny, nx = (yy/s)...; masks["bordino"][ny, nx]`) is deleted.
  - Docstrings updated: no bordino, no nearest sampling, both rings geometric; module docstring's `project_masks` bullet now reads "the same three masks recomputed geometrically on the model's map grid — both rings, no native-mask input".
  - `tests/test_project_masks.py` rewritten (6 tests, same black-box synthetic style): projected dict has exactly `anello_esterno`/`anello_interno`/`satellite`, bool, `(input_size, input_size)`; both rings' cardinal-ray flips at 0.85/1.06 r·s and 0.21/0.27 r·s on 1696→448 and on 1696→768 (the c6 shape, also non-integer); satellite bleed rule intact (same oracle-value-map test, adapted call); a satellite hole at 0.24 r excluded from `anello_interno` on the map grid with the mirrored point in; the retired masks-first signature pinned with `raises(TypeError, match="masks")`. No test feeds a native mask dict — a `[::k]`-style disagreement cannot exist. (One red-phase fix: the flip probes run on a clean piece — the bleed-test hole's exclusion disk at 0.5 r swallows the +x inner-edge probe at ~44 map px; satellite interference is the dedicated tests' business.)
- **Test evidence (TDD red→green):** rewritten file vs old module: 0 passed / 6 failed (5 × signature TypeError, 1 × `KeyError: 'bordino'` from the still-present nearest-sampling path) → after the module change: 6 passed / 0 failed (the two flip tests went red again on the satellite-disk probe collision above, fixed in the tests, then green).
- **Full suite:** `/home/matteopiras/miniconda3/envs/anomaly-poc/bin/python tests/mini_pytest.py tests` on the merged tree → **114 passed, 1 failed**. The 1 is `tests/test_median_template_score.py::test_region_variants_score_through_region_masks` (KeyError `'faccia'`, ticket 04's, left red as instructed). Every test outside it passes, including the 6 rewritten projection tests and ticket 03's landed variant tests. Note: `patchcore_regionale.ipynb` still calls the retired `project_masks(native, row, img, ...)` signature — notebooks are out of this ticket's scope (ticket 06 owns them).
