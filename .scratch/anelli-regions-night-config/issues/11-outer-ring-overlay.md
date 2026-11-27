# 11: anello esterno 0.90–1.06 r; overlay senza il "+" che copre il difetto

**Status:** claimed

**What to build:** fourth user amendment of 2026-11-27 (two items), plus the prose pass left open by ticket 10.

1. **Outer ring recalibration** — `r_in` 0.85 → **0.90** (band 0.90–1.06 r: the ring took too much of the disc's interior):
   - `pixel_baseline.py`: canonical default `r_in=0.90` in **both** `region_masks` and `project_masks` (+ docstrings "0.90–1.06 r");
   - `tests/test_region_masks.py`, `tests/test_project_masks.py`: outer flips move to 0.90 r / 1.06 r (∓4 native px, re-derived scaled probes); the satellite-era center probes are gone — check no test still probes inside (0.85, 0.90) r;
   - `tests/test_median_template_score.py`: the ring defect at 0.95 r stays in band (0.95 > 0.90 ✓) — verify the oracle still holds, TDD decides;
   - `patchcore_regionale.ipynb`: `MASK_KW` `r_in=0.90` (the knobs assert enforces the module defaults);
   - `GLOSSARY.md`: `anello_esterno` entry "0.85–1.06" → "0.90–1.06 × the piece radius".
2. **Overlay cell (last cell)** — remove the green `+` marker of the variant max (it covers the defect, also in the zoom): delete both `ax.plot(... "g+" ...)` lines; retitle the zoom ("zoom {ZOOM_PX}px attorno al max della variante") and drop "+ = max della variante" from the suptitle (keep "x = max grezzo"). The white × raw-max marker stays. The false-alarm selection stays exactly as it is (the 8 worst good(val) — the user confirmed no change).
3. **Prose pass (from ticket 10's flag)** — fenced markdown cells §4/§6/§7 of `patchcore_regionale.ipynb` still mention satelliti/esclusione: rewrite those sentences to the two-ring language (no satellite machinery anywhere in prose).

Spec amendment: appended under `## Comments` (fourth) — the local `spec.md` in the main checkout carries uncommitted amendments; copy the full `## Comments` block verbatim into your branch's `spec.md` with your claim commit (ticket 08's pattern).

**Blocked by:** none (tickets 01–10 resolved and merged).

**Worktree/branch protocol:** see ticket `01-region-set.md` — branch `an/11-outer-ring-overlay` off `anelli-regions-night-config` in worktree `.worktrees/an-11`; TDD skill for the test files; suite baseline on the tip: 114 passed / 0 failed; merge the integration tip into your branch before reporting; do NOT execute any notebook (user-reserved).

**Tests:**
- [ ] outer flips at 0.90 r / 1.06 r (∓4 px) native and projected (448 + 768); inner band untouched (0.25 / 0.34 r)
- [ ] median-template `anelli` oracle exact with the new outer ring
- [ ] notebook `MASK_KW` assert passes (r_in=0.90 = module default); last cell has no `g+` marker and updated titles; whole suite 114/0
