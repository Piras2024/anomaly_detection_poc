# 05: experiments notebook — `anelli` calls + night design entries registered

**Status:** ready-for-agent

**What to build:** the experiments-notebook move of the spec (`.scratch/anelli-regions-night-config/spec.md`, §Implementation Decisions "Other callers", §Solution "The other notebooks and the domain documents move to the same language") in `run_experiments.ipynb`. Source edits only — **historical printed outputs stay untouched** (do not execute, do not clear outputs).

1. **Variant calls → `anelli`.** The classic-baseline section at the bottom (cell index ~21–23): `score_row`'s default variant and the scoring loop `for v in ["anello", "bordi"]` move to `["anelli"]`; docstrings/prints speak the new language (`'anelli'` = `anello_esterno | anello_interno`).
2. **Register the two night design entries under their night names** in the `RUN_DESIGN` list (knobs cell ~3), as commented entries in house style (like every past entry), each annotated with its night provenance:
   - `{"name": "c6", "input_size": 768, "layers": ("layer1", "layer2"), "crop": True, "rotation": False, "tiling": False}` — night winner by AUROC (0.8992, run 20261127_010712, bank `bank_forate_c6_07edc3f3.pt`); its night recipe was **sequential coreset 4096**, which this notebook's shared `POC` (coreset_size=8192) does NOT reproduce: `runner.run_design` passes one `poc` to every entry and design entries cannot carry a coreset override (`validate_design` rejects unknown keys; the runner stays untouched per spec §Out of Scope) — a rerun here would refit a non-night 8192 bank under the c6 name. Note this trap in the comment; the rescore-only trial lives in `patchcore_regionale.ipynb`.
   - `{"name": "c4g1696", "input_size": 1696, "layers": ("layer2", "layer3"), "crop": True, "rotation": False, "tiling": False}` — night winner by recall_ammaccatura (0.525, run 20261127_020540, bank `bank_forate_c4g1696_82e998bd.pt`); sequential 8192 matches this notebook's `POC`, so a rerun here cache-hits the night bank (no refit). Annotate that too.
   - the currently active entries (`c4notiles`, `c491690rotation`) move to comments (house style: retired entries stay as history); the active `RUN_DESIGN` list ends up empty → a rerun prints "no experiments in design" and writes nothing, which is the correct committed state (the trials run in the user's session).

**Blocked by:** 03 (the `anelli` variant name must exist).

**Worktree/branch protocol:** see ticket `01-region-set.md` — branch `an/05-experiments-designs` off `anelli-regions-night-config` in worktree `.worktrees/an-05`; full suite green via `/home/matteopiras/miniconda3/envs/anomaly-poc/bin/python tests/mini_pytest.py tests` (no test file changes expected — this is a notebook-only ticket; run the suite anyway to prove no module broke); merge the integration tip into your branch before reporting.

Provenance numbers come from `poc_output/night_20261126_224213_summary.csv` and spec §Implementation Decisions "Method configuration (notebook)".
