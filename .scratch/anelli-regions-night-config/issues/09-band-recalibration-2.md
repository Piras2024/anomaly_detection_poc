# 09: seconda ricalibrazione — anello_interno = [1.00, 1.36] × il bordo del foro

**Status:** claimed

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
