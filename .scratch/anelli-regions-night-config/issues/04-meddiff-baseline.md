# 04: med-diff baseline notebook + median-template tests onto `anelli`

**Status:** resolved

**What to build:** the med-diff callers' move of the spec (`.scratch/anelli-regions-night-config/spec.md`, §Implementation Decisions "Other callers" + §Testing Decisions "Prior art"):

1. `tests/test_median_template_score.py` — rewrite `test_region_variants_score_through_region_masks` (and its `variant_piece` builder) for the two-ring world:
   - defects as content-free geometry: a dark ring defect at 0.95 r (lands in `anello_esterno`), a dark spot at ≈ 0.24 r (lands inside the `anello_interno` band 0.21–0.27 r); the retired bordino bait (a dark bar through the crop center) contributes **nothing** to the `anelli` score;
   - pin `anelli` composition through `region_variant_mask(masks, "anelli")`: ring-defect-only → the ring defect's plateau; spot-only → the spot's plateau; both → the max of the two; bar-only → baseline ≈ 0 (the mask cannot be dragged by center content);
   - keep the black-box style: uniform plateaus, independent oracle arithmetic, CPU only;
   - update the file docstring (no faccia/anello/bordi language).
2. `baseline_med_diff.ipynb` — variant calls move to `anelli`:
   - knobs cell: `VARIANTS = ["anelli"]`, `VARIANT = "anelli"` (keep `ROTATIONS`, `FPR_TARGET`, `SIGMA_PX` as they are);
   - `score_row` docstring: `'anelli'` = `anello_esterno | anello_interno` via `region_variant_mask` (satelliti esclusi);
   - section markdown mentioning faccia/anello/bordi updated to the new language;
   - **historical printed outputs stay untouched** — edit source only, do not execute, do not clear outputs.

**Blocked by:** 03 (consumes the `anelli` variant).

**Worktree/branch protocol:** see ticket `01-region-set.md` — branch `an/04-meddiff-baseline` off `anelli-regions-night-config` in worktree `.worktrees/an-04`; TDD skill for the test file; full suite green via `/home/matteopiras/miniconda3/envs/anomaly-poc/bin/python tests/mini_pytest.py tests`; merge the integration tip into your branch before reporting.

## Answer

**Branch:** `an/04-meddiff-baseline` in worktree `.worktrees/an-04`, integration tip `anelli-regions-night-config` (a43e6e7 → ee0dc0e) merged clean, no conflicts; branch left checked out, not pushed.

**Commits:**
- `939a5df` an/04: claim ticket 04 (med-diff baseline onto anelli)
- `1e73275` an/04: median-template variant test onto the two-ring anelli world
- `666a185` an/04: baseline_med_diff variant calls move to anelli
- `d74ddc3` Merge branch 'anelli-regions-night-config' into an/04-meddiff-baseline
- (close commit) an/04: close ticket 04 (med-diff baseline) — resolved

**What changed:**

1. `tests/test_median_template_score.py` (TDD skill; seam pre-agreed in the spec: scoring through `region_masks` → `region_variant_mask` → `med_diff_score`, black-box, CPU-only, independent oracle arithmetic):
   - file docstring: faccia/anello/bordi language replaced by the `anelli` composition (`anello_esterno | anello_interno` via `region_variant_mask`);
   - `variant_piece(with_bar)` → `variant_piece(ring=False, spot=False, bar=False)`: dark ring defect at 0.95 r (gray 30 → diff 150, inside `anello_esterno` 255–318 px), dark spot at 0.24 r (gray 90 → diff 90, inside the `anello_interno` band 63–81 px), retired bordino bait = dark bar through the crop center (gray 0; compact, ≥ 12 px inside the band edge so its halo dies before the mask). Disc radius 12 everywhere so each plateau is exact (covers the square kernel's half-diagonal 11.3 px at sigma=2); every dark feature stays sub-area for the satellite filter, so no exclusion disks appear;
   - `test_region_variants_score_through_region_masks` pins the composition through `region_variant_mask(masks, "anelli")`: ring-only → 150.0 (`anello_esterno` is in the union), spot-only → 90.0 (`anello_interno` is in the union), both → 150.0 = max of the two, bar-only → 0.0 (content-free geometry: the mask cannot be dragged by center content).
2. `baseline_med_diff.ipynb` (json-script edit only; round-trip on the untouched file verified byte-for-byte before editing, so structure and ALL historical outputs are preserved — not executed, not cleared):
   - knobs cell: `VARIANTS = ["anelli"]`, `VARIANT = "anelli"` (`ROTATIONS`, `FPR_TARGET`, `SIGMA_PX`, `CROP_MARGIN_PX` untouched);
   - `score_row` docstring: `variant: 'anelli' = anello_esterno | anello_interno via pixel_baseline.region_variant_mask (satelliti esclusi)`;
   - no section markdown mentioned faccia/anello/bordi (the `## 2` markdown only speaks of historical pre-canonicalization prints, still true), so no markdown cell needed a change.

**Red → green evidence** (`/home/matteopiras/miniconda3/envs/anomaly-poc/bin/python tests/mini_pytest.py tests`):
- before: 108 passed, 5 failed — the 1 med-diff failure (`test_region_variants_score_through_region_masks`, KeyError on the retired mask surface) mine to fix, the 4 `test_project_masks.py` failures ticket 02's;
- after my edits, before merge: 109 passed, 4 failed — my file 5/5 green, only ticket 02's four still red, no other test moved;
- after merging the integration tip (which landed ticket 02's projection work): 115 passed, 0 failed.

**Status of the bar:** `tests/test_median_template_score.py` fully green; no test outside it changed status because of my edits (the four projection tests went green with the merged ticket-02 implementation, not with my changes).
