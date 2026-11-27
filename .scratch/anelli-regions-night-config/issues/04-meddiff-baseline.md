# 04: med-diff baseline notebook + median-template tests onto `anelli`

**Status:** ready-for-agent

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
