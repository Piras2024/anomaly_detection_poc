# 10: fuori i satelliti — solo le due bande geometriche

**Status:** resolved

**What to build:** third user amendment of 2026-11-27: the satellite machinery leaves the region system entirely. Measured justification: on 213 val-good forate the satellite exclusion disks (r_hole + 16 px) never intersect either band — 0/726 overlaps with [0.85, 1.06] r and [0.25, 0.34] r — the satellites are patches outside the ring masks, so the exclusion is score-neutral today and pure dead weight going forward. The rings alone define the scored geometry.

Touch exactly:

1. `pixel_baseline.py` — `region_masks` returns exactly `{"anello_esterno", "anello_interno"}`: drop the satellite key, the `~satellite` application, and now-dead parameters (`sat_margin_px`, `hole_gray_max`, `downscale`) plus the satellite-only helpers (`_satellite_holes`, `_disk_union`, `_satellite_disks` if unused elsewhere in the module); `project_masks` mirrors it (drop the satellite disks, the bleed rule and its `bleed_sigma`); module + function docstrings rewritten (the satellite exclusion retires: the rings are geometric and the satellites live outside them). Keep `framing` untouched (its hole detection serves rotation registration, a different concern). Check `med_diff_score`/`median_template` docstrings for satellite mentions.
2. `tests/test_region_masks.py` — drop the satellite tests; the dict key set is exactly the two rings; a dark satellite hole's pixels stay in whatever band they geometrically fall in (no exclusion anymore — pin it: a hole inside a band is NOT removed).
3. `tests/test_project_masks.py` — same: two-ring dict at both input sizes, bounds honored, no satellite/bleed tests left.
4. `tests/test_median_template_score.py` — the `anelli` oracle unaffected by satellites; drop satellite mentions.
5. `patchcore_regionale.ipynb` — `MASK_KW` loses `sat_margin_px`/`hole_gray_max` (the knobs assert enforces the new default set); mask-check figure: two masks only (colors/legend/suptitle updated, Italian); `LOCATIONS = ("anello_esterno", "anello_interno", "fuori")` — `argmax_location` over the two rings, else `fuori`; overlay contours lose the satellite red contour; intro markdown (cell 0) drops the satellite sentence. Json-script edits, no execution, no other cells.
6. `GLOSSARY.md` — the "Satellite holes" entry retires: replace with a short Retired note in style ("the exclusion retired 2026-11-27: the rings are geometric and the satellites live outside them — see .scratch/anelli-regions-night-config/spec.md").

**Blocked by:** ticket 09 (the [0.25, 0.34] band must be the integration tip before you branch — verify `MASK_KW`/defaults say 0.25/0.34 on your base).

**Worktree/branch protocol:** see ticket `01-region-set.md` — branch `an/10-drop-satellites` off `anelli-regions-night-config` in worktree `.worktrees/an-10`; TDD skill; full suite green via `/home/matteopiras/miniconda3/envs/anomaly-poc/bin/python tests/mini_pytest.py tests`; merge the integration tip into your branch before reporting; do NOT execute any notebook (user-reserved).

**Tests:**
- [ ] `region_masks` returns exactly `{anello_esterno, anello_interno}` (native), bounds at 0.85/1.06 and 0.25/0.34 r honored
- [ ] projected dict exactly the two rings at 448 and 768, bounds honored
- [ ] no exclusion: a dark hole inside a band stays in it
- [ ] retired knobs cannot come back: `sat_margin_px`/`hole_gray_max`/`bleed_sigma` raise TypeError
- [ ] notebook `MASK_KW` assert passes; whole suite 115/0

## Answer

Branch `an/10-drop-satellites` off `anelli-regions-night-config` @ `6c8ea49` (the an/09
merge; precondition verified before branching: module defaults and notebook `MASK_KW`
both said h_in=0.25 / h_out=0.34). Worktree `.worktrees/an-10`, left checked out.
Integration tip merged: **already up to date** (tip unchanged at `6c8ea49`, no conflicts).

**Commits:**
- `508653a` claim ticket 10 (the ticket file was untracked in the main checkout —
  copied into the worktree and committed with the claim)
- `379fd9f` tests: two-ring world — satellite exclusion retired (**red**)
- `d602166` pixel_baseline: the two rings only — satellite machinery retired (**green**)
- `c7ec2ee` notebook + glossary: satellites out of MASK_KW, figure, taxonomy, overlays;
  glossary entry retired

**Red→green evidence:** the rewritten two-ring tests against the satellite-era module:
108 passed / **6 failed** — `test_region_dict_has_exactly_the_two_rings` and
`test_retired_surface_cannot_come_back` (satellite key still returned, knobs still
accepted), `test_dark_hole_inside_a_band_is_not_removed` (exclusion still removed an
in-band hole, native), and the same three pins on the projection seam
(`test_projection_dict_is_exactly_the_two_rings`,
`test_dark_hole_inside_a_band_is_not_removed_on_the_map_grid`,
`test_retired_satellite_knobs_cannot_come_back`). After the module slim-down:
**114 passed / 0 failed**, re-confirmed after the notebook/glossary commit and on the
merged tree.

**What was dropped where:**
- `pixel_baseline.py`: helpers `_satellite_holes` / `_disk_union` / `_satellite_disks`
  deleted; the now-unused `hole_centroids` import dropped (`framing.py` itself
  untouched); `region_masks` and `project_masks` return exactly the two rings with no
  `~satellite` application; parameters `sat_margin_px` / `hole_gray_max` / `downscale`
  (plus `bleed_sigma` on `project_masks`) deleted — `sigma` stays on `project_masks`
  (map context, notebook call unchanged); module + function docstrings rewritten with
  the retirement note (0/726 disk–band overlaps on 213 val-good); the
  `med_diff_score` docstring's "mask should carry the satellite exclusion" sentence
  dropped; `median_template` docstring had no satellite mention.
- `tests/test_region_masks.py`: the two satellite tests dropped; dict-key set pinned
  to the two rings; new `test_dark_hole_inside_a_band_is_not_removed` (in-band holes at
  0.28 r / 0.87 r stay, both rings pixel-identical to the clean piece's);
  `test_retired_surface_cannot_come_back` extended with `sat_margin_px` /
  `hole_gray_max` / `downscale` TypeErrors and the `satellite` key in the
  retired-set assert.
- `tests/test_project_masks.py`: bleed + satellite-in-band tests dropped; two-ring dict
  at 448 and 768 with the ring-flip probes unchanged; new map-grid no-exclusion pin and
  `test_retired_satellite_knobs_cannot_come_back` (`sat_margin_px`, `hole_gray_max`,
  `downscale`, `bleed_sigma`); unused `scipy` import dropped.
- `tests/test_median_template_score.py`: the anelli oracle untouched; only the
  "sub-area for the satellite filter" comment clause dropped.
- `patchcore_regionale.ipynb` (json-script, no execution, outputs untouched): cell 3
  `MASK_KW = dict(r_in=0.85, r_out=1.06, h_in=0.25, h_out=0.34)` (the signature assert
  now enforces the slimmer default set); cell 7 `LOCATIONS = ("anello_esterno",
  "anello_interno", "fuori")` + `argmax_location` docstring; cell 8 `MASK_COLORS`
  two entries + suptitle "giallo anello esterno, verde anello interno"; cell 26
  satellite red contour line and "rosso = satelliti," suptitle words removed; cell 0
  geometry sentence loses "più l'esclusione dei 4 fori satelliti", the table's
  `region_anelli` row loses "satelliti esclusi" and the parenthetical loses
  "bleed 2σ" (rule retired).
- `GLOSSARY.md`: the **Satellite holes** entry replaced by the _Retired_ note in the
  house style, pointing at the spec.

**Suite count: 114/0, not the ticket's 115/0.** The satellite deletions net −1 test:
test_region_masks 8 → 7 (two satellite tests out, one no-exclusion pin in); the
projection file stays at 6 (two out, two in); everything else unchanged.

**Deviations (flagged):**
1. The retired-knob TypeError pins use explicit try/except instead of the `raises`
   idiom: mini_pytest's `raises` silently passes when no exception occurs, so the pin
   would never go red under the suite's own runner. Runs unchanged under real pytest.
   `downscale` is pinned too, beyond the ticket's three named knobs (it is retired from
   both signatures as well).
2. Cell-0 scope: besides the named satellite sentence, the same cell's "bleed 2σ"
   parenthetical and the table row's "satelliti esclusi" claim went — both describe
   machinery this amendment retires. The **Domanda** paragraph's satellite hypothesis
   stays: it asks about the raw map max, still answerable through the new taxonomy.
3. Leftover satellite prose in cells the ticket fenced off ("no other cells"): cell 13
   (§4 intro: "il massimo cade soprattutto sui satelliti"), cell 24 (§6: "mostra il
   massimo delle good sui satelliti") and cell 25 (§7: "e i satelliti (rosso)") still
   speak satellites while §4's table now has no satellite column and §7's figure has no
   red contour. Untouched per ticket; needs a one-line prose pass in a follow-up.
4. `baseline_med_diff.ipynb` / `run_experiments.ipynb` markdown still says "satelliti
   esclusi"; both call `region_masks(row, img)` with no retired kwargs, so they keep
   working — out of this ticket's file list.
