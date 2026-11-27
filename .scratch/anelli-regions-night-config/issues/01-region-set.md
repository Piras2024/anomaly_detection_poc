# 01: region set — two geometric rings in `pixel_baseline.region_masks`

**Status:** ready-for-agent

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
