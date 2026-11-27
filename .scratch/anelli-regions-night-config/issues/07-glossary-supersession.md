# 07: glossary + supersession notes

**Status:** ready-for-agent

**What to build:** the documents move of the spec (`.scratch/anelli-regions-night-config/spec.md`, §Implementation Decisions "Documents", §Solution last sentence):

1. **`GLOSSARY.md`** — the Regions section moves to the two-ring language:
   - retire **Faccia** and **Bordino** (delete their entries);
   - replace the **Anello** entry with **anello_esterno** — the geometric ring 0.85–1.06 × the piece radius about the piece center, where rim defects (bave di bordo, ammaccature di bordo) live;
   - add **anello_interno** — the geometric ring 0.21–0.27 × the piece radius about the piece center (0.85–1.06 × the central-hole edge at ≈ 0.25 r), hugging the measured hole rim where drilling bave appear; content-free geometry so a defect cannot drag its own mask;
   - add **anelli** — the composed scoring variant `anello_esterno | anello_interno`, the study's headline mask, defined once in `pixel_baseline.region_variant_mask`;
   - keep the **Satellite holes** entry (unchanged machinery, exclusion applied to both rings);
   - keep the existing _Avoid:_ style per entry.
2. **Supersession notes** — the scratch specs/issues of the superseded efforts get a short note at the top pointing here (`.scratch/anelli-regions-night-config/spec.md`), so an AFK agent never implements the retired region set from stale specs:
   - `.scratch/pixel-baseline/spec.md` + its four issues (`issues/01…04`);
   - `.scratch/patchcore-regionale/spec.md` + its issue (`issues/01-stage-a-1696.md`);
   - one line each, e.g. `> [2026-11-27] Superseded by .scratch/anelli-regions-night-config/spec.md: the region set is now anello_esterno/anello_interno/anelli (faccia and bordino retired), and the regional notebook rescores the night's c6 / c4g1696 banks.` — keep the rest of each file untouched.

**Blocked by:** none.

**Worktree/branch protocol:** see ticket `01-region-set.md` — branch `an/07-glossary-supersession` off `anelli-regions-night-config` in worktree `.worktrees/an-07`; full suite green via `/home/matteopiras/miniconda3/envs/anomaly-poc/bin/python tests/mini_pytest.py tests` (docs-only ticket; run it anyway); merge the integration tip into your branch before reporting.
