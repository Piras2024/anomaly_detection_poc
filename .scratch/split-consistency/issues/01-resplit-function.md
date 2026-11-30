# 01: intake resplit — pure whole-tray reshuffle of the good split

**Status:** resolved
**Blocked by:** None (can start immediately).

**What to build:** `intake.py` gains the spec's single new seam — a pure read-side
resplit function (suggested name `resplit_good_by_tray(manifest, condition, seed)`,
final name yours) that redraws the train/val split of the good in-POC rows of ONE
condition by reshuffling whole trays with the original greedy-20% protocol, and a
second pure helper for the notebook's collision handling (suggested name
`distinct_resplits(manifest, condition, seeds=(1, 2, 3), anchor=42)`). Everything
else passes through untouched: scrap, gray, excluded rows and every column are
copied through unmodified — this is the read-side copy of the write-side
`assign_split` (prepare_dataset.py:66), the same duplication convention already
used for the verdict grammar and for `build_merged_manifest`.

Greedy protocol (bit-identical to the write side, seed is the ONLY difference):
`trays = good.tray.unique().tolist()` (first-appearance order), shuffle with
`random.Random(seed)`, `target = int(n_good * 0.2)`, add a tray to val while the
accumulation is below `target` at the moment the tray is considered (so val may
overshoot; frame-clipped good participate in the count exactly as prep counted
them — split_rows re-excludes them from train at read time, that exclusion stays
intact downstream). Good rows land on `split` "val"/"train"; NO other row's split
may change (no scrap is ever moved to val — scrap stays in test under every seed).

Function contract (spec, Implementation Decisions):
- Deterministic from (rows, seed): no I/O, no globals, input manifest never mutated;
  returns a full manifest COPY with the split column rewritten on the good only.
- Loud asserts, merged-builder style: row count preserved (nothing created, nothing
  lost); per-condition good count conserved (pinned module constants for the two
  real conditions — forate 686, non_forate 963 — the `MERGED_VAL_GOOD` precedent);
  only good rows changed (every non-good split value identical); guard: the resplit's
  val-good count must be ≥ 50 or the function raises (below it the 5% quantile
  degenerates). The pinned counts apply to the known conditions; the guard applies
  always.
- `distinct_resplits` verifies that the assignments for the requested seeds are
  pairwise distinct AND distinct from the anchor seed's val-tray set; on collision
  it advances the colliding seed by 1 (recompute, re-check) until distinct —
  deterministic and documented. Returns what the notebook needs without re-deriving:
  per requested seed, the seed actually used and its resplit manifest.

Tests (spec Testing Decisions): synthetic DataFrames built in the test file, CPU
only, no files, no GPU; black-box through the new seam and verified through
`intake.split_rows` — the same selection the runner consumes. Cases:
- determinism: same seed → identical split (and identical to a second call);
- whole trays: no tray straddles train/val in any bucket split_rows produces;
- conservation: counts conserved, no rows created/lost, non-good rows untouched;
- frame-clipped good preserved downstream: resplit does not resurrect them into the
  training bucket (split_rows still excludes them; val-good keeps them);
- no scrap in val under any seed: scrap split marks identical to the input;
- guard: a manifest whose greedy val-good lands under 50 raises explicitly;
- distinctness: assignments for distinct seeds differ, and a seeded collision
  advances deterministically (engineer a small tray set where two seeds collide).

Test shape precedent: `tests/test_merged_builder.py` (spec-shaped replica at the
real pinned counts: forate 4 good trays 50/187/213/236 = 686, non_forate 9 good
trays 2/3/35/51/70/138/208/217/239 = 963; scraps forate ammaccatura 59/bave 91/
graffio 27 = 177, non_forate untagged 100/ammaccatura 18/graffio 6/bave 1 = 125 —
all split=test) plus the intake-test row style of `tests/test_intake_val_scrap.py`
and `tests/test_intake_gray_split.py`. The guard case uses a small synthetic
third condition (the pinned asserts only bind forate/non_forate).

- Context: spec `.scratch/split-consistency/spec.md` (Implementation + Testing
  Decisions are binding; Further Notes document why seed alone is the real
  randomization). Read-side precedents: `intake.py` (module docstring,
  `build_merged_manifest` for the loud-assert + constants pattern),
  `prepare_dataset.py:66` (`assign_split`, frozen write side). The runner consumer
  is untouched: `runner.py` reads buckets via `intake.split_rows`.
- Verified facts (real manifest, poc_output/manifest.csv): forate val-good today =
  the 213 tray AR230524155335; non_forate val-good today = 2+239+51+70 = 362; zero
  scrap in val in both conditions. The greedy at seed 42 on the loaded manifest
  reproduces today's assignment (same row order → same tray first-appearance order)
  — worth asserting in the notebook, not here.
- Runtime: conda env `anomaly-poc`; suite runs via
  `/home/matteopiras/miniconda3/envs/anomaly-poc/bin/python tests/mini_pytest.py tests`
  (`just` crashes in this sandbox — DBus transient-scope; pytest is not
  pip-installable). Tests in canonical pytest style, collected by
  tests/mini_pytest.py. Baseline on main: 292 passed, 2 failed — pre-existing
  night_run working-tree drift (`test_night_block_filter::
  test_g_block_sits_after_e_and_is_the_last_static_block`,
  `test_night_merged_sweep::test_merged_plan_is_a_small_frozen_knob_sweep`);
  unrelated to this spec, do not fix, do not let them block you. Your tests and the
  full intake/threshold suites must pass.
- Out of scope: any change to prepare_dataset.py, runner.py, evaluation.py; the
  notebook (tickets 02–03); merged condition; augmentation/gray_split arms.

## Answer

Branch `spc/01-resplit-function`, commit 7782019 (on top of 112c3d1; merged back with
split-consistency, already up to date). Suite: 304 passed, 0 failed (294 baseline on
this commit + 10 new in tests/test_split_resplit.py; the two pre-existing night_run
failures do not reproduce in this worktree — same 294-test total, 0 failed here).
Public names: `resplit_good_by_tray(manifest, condition, seed)` and
`distinct_resplits(manifest, condition, seeds=(1, 2, 3), anchor=42)` returning
`(used_seed, resplit_manifest)` tuples, plus constants `RESPLIT_GOOD_COUNTS`
(forate 686 / non_forate 963), `RESPLIT_MIN_VAL_GOOD` = 50. Two documented
additions beyond the letter of the ticket: a loud `AssertionError` (bounded at 1000
advances) when a degenerate tray structure can never yield distinct val-tray sets,
and hand-derived val-tray pins in the tests derived from the documented greedy on
the fixture's tray order. Ruff: only the repo-wide pre-existing EXE001 shebang
finding, none from the new code.
