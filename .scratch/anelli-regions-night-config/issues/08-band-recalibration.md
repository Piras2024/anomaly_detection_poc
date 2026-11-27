# 08: recalibrazione banda anello_interno — [0.94, 1.06] × il bordo del foro

**Status:** resolved

**What to build:** user amendment of 2026-11-27 after the mask-check gate on real data: the band `[0.21, 0.27]` straddles the hole edge (measured **0.250 r**, p5–p95 0.246–0.254, n=213 val-good forate) with ~40 % of its pixels in the hole's void — the ring "floats in the empty space". The band moves to **`h_in = 0.235`, `h_out = 0.265`** = **[0.94, 1.06] × the hole edge**: almost entirely on the rim surface, small tail into the void. Spec amendment appended to `spec.md` (## Comments).

Touch exactly:

1. `pixel_baseline.py` — canonical defaults `h_in=0.235`, `h_out=0.265` in **both** `region_masks` and `project_masks` signatures; docstrings updated ("equivalent to [0.94, 1.06] × the measured hole edge at ≈ 0.25 r, almost entirely on the rim surface" replacing the 0.85–1.06-of-hole-radius wording).
2. `tests/test_region_masks.py` — inner-band bound flips move to 0.235 r / 0.265 r (∓4 px probes); the in-band probe point adjusts (e.g. 0.25 r); everything else unchanged.
3. `tests/test_project_masks.py` — same bound updates at both input sizes (scaled probes re-derived from h_in/h_out).
4. `tests/test_median_template_score.py` — the inner-defect spot sits at ≈ 0.24 r, inside the new band but with thin margin (band inner edge 0.235 r at r=300 → 70.5 px vs spot center 72 px); move the spot to ≈ 0.25 r (mid-band) if its exact-plateau oracle needs the margin — TDD decides, oracle arithmetic stays independent.
5. `patchcore_regionale.ipynb` — `MASK_KW`: `h_in=0.235, h_out=0.265`. The existing `assert MASK_KW == {module defaults}` (knobs cell) then enforces consistency for free. Json-script edit, no execution, no other cell touched.
6. `GLOSSARY.md` — `anello_interno` entry: "0.21–0.27" → "0.235–0.265 × the piece radius ([0.94, 1.06] × the central-hole edge at ≈ 0.25 r), almost entirely on the rim surface where drilling bave appear"; drop any "0.85–1.06 ×" wording there.

**Blocked by:** none (all prior tickets resolved).

**Worktree/branch protocol:** see ticket `01-region-set.md` — branch `an/08-band-recalibration` off `anelli-regions-night-config` in worktree `.worktrees/an-08`; TDD skill for the test files; full suite green via `/home/matteopiras/miniconda3/envs/anomaly-poc/bin/python tests/mini_pytest.py tests` (115 passed baseline — no reds expected anywhere at start); merge the integration tip into your branch before reporting; do NOT execute any notebook (user-reserved).

**Tests:**
- [ ] inner-band flips honored at 0.235 r / 0.265 r (∓4 px) about the piece center, native and projected (448 + 768)
- [ ] a satellite hole inside the band still excluded from `anello_interno`
- [ ] median-template `anelli` oracle still exact with the new band
- [ ] notebook `MASK_KW` assert passes (knobs = module defaults) and the whole suite is 115/0

## Answer

- **Branch:** `an/08-band-recalibration` (worktree `.worktrees/an-08`), head `e1c8f46`, based on `anelli-regions-night-config` @ `082d692`; integration tip merged back — "Already up to date" (base = tip, no conflicts). Not merged into the integration branch, not pushed.
- **Commits:** `e36c722` claim (ticket + the spec.md ## Comments amendment, which was still uncommitted in the main checkout — copied verbatim so the branch is self-consistent) · `58bb334` tests to the new bounds (red) · `2b2fb96` module default flip (green) · `e1c8f46` notebook `MASK_KW` + glossary.
- **Red → green:** with the tests moved to `h_in=0.235` / `h_out=0.265` and the module at the old defaults, exactly the 4 inner-band bound tests failed (native flips, NaN-bbox fallback flips, projected flips at 448 and 768) — `111 passed, 4 failed`. After flipping `region_masks`/`project_masks` defaults + docstrings: `115 passed, 0 failed`. The notebook knobs assert was replayed outside the notebook (exec of the single `MASK_KW = dict(...)` line vs `signature(region_masks)`): holds with `h_in=0.235, h_out=0.265`.
- **Median-template spot margin decision:** the spot stays at 0.24 r (72 px at r=300) — TDD showed the exact-plateau oracle passes unchanged with the new band (spot center rr = 72.0 px is deterministically ≥ the 70.5 px inner edge; plateau exactness is band-independent), so the move to 0.25 r was not needed. Only the band-wording comments were updated (0.235–0.265 r / 70.5–79.5 px).
- **Deviations from "everything else unchanged":** (1) the bordino-bait witness pixel in `test_content_cannot_drag_the_rings` moved from (400, 357) (rr ≈ 66, no longer in-band) to (400, 345) (rr ≈ 78, mid-band ≈ 0.25 r) so the bait still "actually crosses the band"; (2) the NaN-bbox mid-band probe moved 175 → 182 px (≈ 0.25 × 730) with its comment; (3) the notebook's intro markdown cell still says "0.21–0.27 r" — left untouched per the MASK_KW-line-only rule (prose cell, user-reserved).
- **Suite:** 115 passed / 0 failed (baseline preserved).
