# 03: variant composition — one composed variant `anelli`

**Status:** ready-for-agent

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
