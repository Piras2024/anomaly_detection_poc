# 11: anello esterno 0.90–1.06 r; overlay senza il "+" che copre il difetto

**Status:** resolved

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

## Answer

Branch `an/11-outer-ring-overlay` (worktree `.worktrees/an-11`), head `693d20e`, cut from
`anelli-regions-night-config` @ 3fed085; integration tip merged — "Already up to date"
(3fed085 is an ancestor; no conflicts). Not merged into the integration branch, not pushed.

Commits:
- `5a12dec` claim ticket 11: outer ring 0.90 + overlay cleanup (with spec amendment)
  — the full `## Comments` block copied verbatim from the main checkout's local spec.md
  (amendments 1–4, including the fourth); ticket file added with `Status: claimed`
  (ticket-08 pattern: the ticket existed only as an untracked file in the main checkout).
- `d677f60` outer ring r_in 0.85 -> 0.90: module default + bounds tests red->green (suite 114/0)
- `693d20e` notebook + glossary: MASK_KW r_in 0.90, overlay without the variant-max "+"
  marker, two-ring prose pass (§4/§6/§7)

Red→green (TDD, `python tests/mini_pytest.py tests` from the worktree):
- RED after moving the outer probes to 0.90 r / 1.06 r in `test_region_masks.py` +
  `test_project_masks.py` with the module still at 0.85: **111 passed, 3 failed** —
  exactly the outer-bound tests (`test_outer_ring_bounds_honored_about_the_piece_center`,
  `test_both_rings_flip_at_the_geometry_radii_on_1696_to_448`,
  `test_both_rings_flip_at_the_geometry_radii_on_1696_to_768`).
- GREEN after flipping `region_masks`/`project_masks` defaults to `r_in=0.90` (+ docstrings
  "0.90–1.06 r"): **114 passed, 0 failed**, re-confirmed after the notebook/glossary commit.
- Median-template `anelli` oracle unchanged and exact: the ring defect at 0.95 r (disc
  273–297 px at r=300) stays inside the 0.90–1.06 band (270–318 px); only its comment's
  band arithmetic updated (255→270 px lower edge). No test probes inside (0.85, 0.90) r:
  the satellite-era 0.87 r outer probe moved to 0.95 r; the NaN-bbox outer-ring-empties
  argument restated for 0.90 (657 px still clears the crop's max rr ~566).

Overlay cell (last cell, json-script only, no execution, stored outputs untouched):
both `ax.plot(..., "g+", ...)` lines deleted (full view + zoom); zoom retitled
"zoom {ZOOM_PX}px attorno al max della variante"; suptitle drops "+ = max della variante"
(keeps "x = max grezzo"); white × raw-max marker and the false-alarm selection
(8 worst good(val) by `region_anelli`) untouched. `MASK_KW = dict(r_in=0.90, ...)`;
the knobs assert pins it to the module defaults.

Prose pass (satelliti/esclusione → two-ring language), notebook markdown cells:
- §4 ("Diagnosi"): the good-max sentence now reads "fuori dagli anelli (o dentro uno dei due)".
- §6 ("Letture"): "il massimo delle good sui satelliti" → "fuori dagli anelli".
- §7 ("Overlay"): dropped "e i satelliti (rosso)" and the "`+` = massimo della variante"
  legend; zoom now "attorno al max della variante".

Glossary: `anello_esterno` entry "0.85–1.06" → "0.90–1.06 × the piece radius".

Deviation (minor, same amendment spirit): the intro cell's **Geometria** line
"`anello_esterno` (0.85–1.06 r)" → "(0.90–1.06 r)" — a stale band number in the same file
as the new `MASK_KW`, updated like the glossary entry. The intro "Domanda" sentence about
the raw-map max being dominated by the 4 satellite holes stays: it describes the `max`
column's hypothesis (whole-map, rings not applied), not exclusion machinery, and the
ticket's prose pass scopes §4/§6/§7.
