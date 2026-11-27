# 01: region set — two geometric rings in `pixel_baseline.region_masks`

**Status:** resolved

**What to build:** the module-level region-set change of the spec (`.scratch/anelli-regions-night-config/spec.md`, §Implementation Decisions "Region set (module)" + "Deletions (module)") in `pixel_baseline.py`, plus its test file rewrite.

`region_masks(row, img, …)` returns **exactly** three masks (dict keys):

- `"anello_esterno"` — the existing outer ring, unchanged geometry (0.85–1.06 r about the piece center), renamed key (was `"anello"`);
- `"anello_interno"` — NEW geometric ring `h_in·r ≤ rr ≤ h_out·r` about the piece center, canonical module defaults `h_in = 0.21`, `h_out = 0.27` (equivalent to 0.85–1.06 × the hole edge at ≈ 0.25 r). Pure geometry about the piece center: content (dark pixels, components) must not influence it in any way;
- `"satellite"` — the exclusion union, unchanged machinery, still applied to **every** region mask.

Deletions: `faccia`, the content-based `bordino`, the `_bordino` helper, the `hole_dilation` parameter. The `hole_gray_max` parameter stays (satellite hole detection still needs it). All knobs stay named parameters with canonical defaults (ring fractions 0.85/1.06, h_in 0.21, h_out 0.27, hole gray 80, satellite margin 16, fallback radius 730). Update the module docstring's public-surface and canonical-rules paragraphs to the new language (ticket 03 owns `region_variant_mask`, ticket 02 owns `project_masks` — do not change their bodies, but the docstring may already describe the target surface).

**Blocked by:** none.

**Worktree/branch protocol** (same for every ticket of this spec):

- integration branch: `anelli-regions-night-config` (worktree-based-on check: `git merge-base --is-ancestor anelli-regions-night-config HEAD` after branching, or just branch from it: `git worktree add .worktrees/an-01 -b an/01-region-set anelli-regions-night-config` from the main checkout `/home/matteopiras/anomaly_detection_poc`);
- build with the `tdd` skill; tests run with
  `/home/matteopiras/miniconda3/envs/anomaly-poc/bin/python tests/mini_pytest.py tests` (whole suite must pass);
- before reporting done: merge the integration branch tip into your branch (`git merge anelli-regions-night-config`), resolve conflicts if any, and leave the branch checked out in your worktree;
- the merger (not you) merges your branch into the integration branch.

**Tests** (rewrite `tests/test_region_masks.py`; keep the black-box synthetic style of `tests/pixel_testkit.py` — CPU only, no dataset, no real images):

- [ ] the dict has exactly the keys `anello_esterno`, `anello_interno`, `satellite` — nothing else in it
- [ ] outer-ring bounds honored about the piece center (cardinal-ray flips within ±4 px of 0.85 r and 1.06 r, existing test adapted to the new key)
- [ ] inner-ring bounds honored: flips at `h_in·r` and `h_out·r` (∓4 px); the center is NOT in `anello_interno`; a point at 0.24 r is; a satellite hole sitting inside the band is excluded from `anello_interno` (exclusion applied to every region), the mirrored point across the center stays in
- [ ] content cannot drag the inner ring: a dark bar/component through the crop center (the retired bordino bait) leaves `anello_interno` pixel-identical to the clean piece's
- [ ] rows without a measured bbox (NaN bbox_d) build both rings on the fallback radius path (recorded ~730): `anello_esterno` empty on the fixed crop rect, `anello_interno` a non-empty band about the crop center
- [ ] retired surface cannot come back: passing `hole_dilation=` raises TypeError; the dict has no `faccia`/`bordino`/`anello` keys

## Answer

- **Branch:** `an/01-region-set` (worktree `.worktrees/an-01`), head `7be7511` — integration tip `5636e5f` already an ancestor, `git merge anelli-regions-night-config` = "Already up to date", no conflicts; branch left checked out.
- **What changed** (commits `d0308f2`, `7be7511`; claim `2553d7c`):
  - `pixel_baseline.py`: `region_masks` now returns exactly three masks — `anello_esterno` (the outer ring, unchanged 0.85–1.06 r geometry, renamed key), `anello_interno` (new geometric band `h_in·r ≤ rr ≤ h_out·r` about the piece center, canonical defaults `h_in=0.21`, `h_out=0.27`) and `satellite` (unchanged machinery, applied to every region). New named knobs `h_in`/`h_out` placed after `r_in`/`r_out` (mirroring ticket 02's projected signature). Deleted: `faccia`, the content-based `bordino`, the `_bordino` helper, the `hole_dilation` parameter; `hole_gray_max` stays. Module docstring's public-surface and canonical-rules paragraphs rewritten to the two-ring language (`anelli` composition named as the target surface; `region_variant_mask`/`project_masks` bodies untouched — tickets 03/02 own them).
  - `tests/test_region_masks.py`: rewritten (8 tests, same black-box synthetic style) — dict keys exactly the three; cardinal-ray flips at 0.85/1.06 r and 0.21/0.27 r (±4 px) about the piece center; center in no ring, 0.24 r in `anello_interno`; satellite margin (hole_r+16) and in-band exclusion on both rings with mirrored points in; dark bar through the crop center (the retired bordino bait, actually crossing the band) leaves both rings pixel-identical to the clean piece's; NaN-bbox fallback (~730) builds both rings on the crop center (`anello_esterno` empty, band flips pinned); `hole_dilation=` raises TypeError and no `faccia`/`bordino`/`anello` keys can come back.
- **Test evidence (TDD red→green):** slice 1 — new dict/bounds tests vs old module: 0 passed / 3 failed (KeyError `anello_interno`/`anello_esterno`) → after the module change: 3 passed / 0 failed; slices 2–3 (satellite margin, per-region exclusion, content-independence, fallback, retired surface): 8 passed / 0 failed final file.
- **Full suite:** `/home/matteopiras/miniconda3/envs/anomaly-poc/bin/python tests/mini_pytest.py tests` → **107 passed, 5 failed**. The 5 are the pre-existing tests of the retired surface in `tests/test_project_masks.py` (4 × KeyError `'bordino'` — `project_masks`' nearest-sampling path, ticket 02 owns the rewrite) and `tests/test_median_template_score.py::test_region_variants_score_through_region_masks` (KeyError `'faccia'`, ticket 04 owns the rewrite). They go green when those tickets land; every other test passes, including all 8 new ones.
