# 03: variant composition — one composed variant `anelli`

**Status:** resolved

**What to build:** the variant-composition change of the spec (`.scratch/anelli-regions-night-config/spec.md`, §Implementation Decisions "Variant composition (module)") in `pixel_baseline.region_variant_mask`, plus its test file rewrite.

`region_variant_mask(masks, variant)` accepts exactly one name:

- `"anelli"` → `masks["anello_esterno"] | masks["anello_interno"]` — the single canonical home of the composition; notebooks never hand-compose;
- every other name — including the retired `"faccia"`, `"anello"`, `"bordi"`, `"bordino"` — raises `ValueError` (pinning that they cannot come back; keep the "expected 'anelli'" style message).

This stays the single home of the composition. Do not touch `region_masks`/`project_masks` (tickets 01/02 own them); the module docstring may already speak the target surface.

**Blocked by:** 01 (same file; consumes the new mask keys).

**Worktree/branch protocol:** see ticket `01-region-set.md` — branch `an/03-variant-anelli` off `anelli-regions-night-config` in worktree `.worktrees/an-03`; TDD skill; full suite green via `/home/matteopiras/miniconda3/envs/anomaly-poc/bin/python tests/mini_pytest.py tests`; merge the integration tip into your branch before reporting.

**Tests** (rewrite `tests/test_region_variant_mask.py`):

- [ ] `anelli` returns exactly the union `anello_esterno | anello_interno` (hand-composed oracle on a small synthetic dict with the new keys)
- [ ] every retired name raises ValueError: `faccia`, `anello`, `bordi`, `bordino`, plus one nonsense name

## Answer

- **Branch:** `an/03-variant-anelli` (worktree `.worktrees/an-03`), based off `anelli-regions-night-config` @ d7058b7.
- **Commits:**
  - `df9fc5a` claim ticket 03 (variant composition anelli)
  - `422ca44` an/03: variant composition — region_variant_mask accepts only anelli
- **What changed:**
  - `pixel_baseline.region_variant_mask`: accepts exactly `"anelli"` → `masks["anello_esterno"] | masks["anello_interno"]`; every other name (retired `faccia`, `anello`, `bordi`, `bordino` included) raises `ValueError("unknown variant ...: expected 'anelli'")`. Docstring rewritten to the single-variant surface. Nothing else in the module touched (`region_masks`/`project_masks` stay with tickets 01/02).
  - `tests/test_region_variant_mask.py` rewritten: (1) `anelli` returns exactly the hand-composed union of the two rings on a small synthetic dict with the new keys (and the satellite disk stays out); (2) `faccia`, `anello`, `bordi`, `bordino` + one nonsense name each raise ValueError matching "anelli".
- **Red → green evidence:**
  - Red (before the module edit): `test_region_variant_mask.py` 0 passed, 2 failed — `anelli` hit the old `ValueError: expected 'faccia', 'anello' or 'bordi'`; retired names hit the old `KeyError: 'faccia'`.
  - Green: `test_region_variant_mask.py` 2/2 passed.
  - Full suite from the worktree (`python tests/mini_pytest.py tests`): **108 passed, 5 failed** — the failures are exactly the 5 expected in-flight ones (4 × `test_project_masks.py` = ticket 02, 1 × `test_median_template_score.py` = ticket 04); no test outside my file changed status.
- **Merge state:** `git merge anelli-regions-night-config` → "Already up to date" (integration tip d7058b7 is an ancestor of the branch head; ticket 02 had not landed, so no docstring conflict). Branch left checked out in `.worktrees/an-03`; integration branch not touched, nothing pushed.
