# 02: Runner shrinks to orchestration (split → bank → score → write)

**What to build:** The runner calls the seam once per bucket and stops touching feature
extraction or maps: row splitting, crop-fallback filling, bank fit/load (both modes),
bucket looping, artifact writing and metrics stay the runner's; BOTH scoring branches
(the global inline loop and the tiled per-image loop) are replaced by one
`recs[bucket] = score_rows(rows, root, extractor, bank, cfg, poc)` call each.

Artifacts and their schema do not change: scores.csv keeps its exact columns and its
score values (latency_ms values legitimately change — timing is nondeterministic and the
warmup rule moved); config.json keeps its exact keys; metrics.json stays evaluate_run()
output; maps.npz + maps_index.json keep their format AND their current content — the
maps-sample writer must produce maps identical to the current implementation (tiled runs
store the canvas downsampled by 4, `canvas[::4, ::4]`; global runs store the full
working-resolution map). The [::4,::4] slice moves into the artifact writer, since the
seam now returns the map at native/working resolution. The keep_maps deterministic
sampling logic is unchanged.

Docstrings: runner.py's latency/warmup paragraph is replaced by a pointer to the scoring
module (one rule, owned there); the runner reads as split → bank → score → write.
tiling.py's module docstring stops describing scoring latency (scoring lives in the
scoring module now).

**Blocked by:** 01 (scoring seam module).

**Status:** resolved

- [x] Both scoring branches collapse to one score_rows call per bucket; the global inline
      loop and the tiled record loop are deleted from runner.py
- [x] Runner keeps: row splitting, crop-fallback filling (global branch), bank fit/load
      (global MemoryBank.fit + tiled pool loop), bucket looping, artifact writing,
      metrics; run()/run_design() signatures unchanged; config.json unchanged
- [x] Artifacts unchanged: scores.csv columns (score values equal for same cfg + bank);
      maps.npz/maps_index.json content identical to the current implementation (tiled
      entries canvas[::4,::4], global entries the full map; float16; same deterministic
      sample); metrics.json shape
- [x] runner.py + tiling.py docstrings updated (latency/warmup rule owned by the scoring
      module); no dead imports in runner.py (F, ndimage, score_image_tiled, … pruned)
      → NOTE: tiling.py needed no edit — its module docstring already stopped describing
      scoring latency in ticket 01 (it points the scoring itself, latency rule included,
      to `scoring.score_rows`); verified compliant for this ticket.
- [x] verify_restore.py and evaluation.py untouched
- [x] Full suite green via the direct command (see Comments); `import runner` clean;
      `python -m py_compile verify_restore.py` clean

## Comments

- Context: spec `.scratch/scoring-seam/spec.md`; seam contract (records, warmup, latency)
  in `.scratch/scoring-seam/issues/01-scoring-seam-module.md`; scoring module from
  ticket 01; runner seams to touch: `run()`'s two scoring branches, the scores.csv writer,
  the maps.npz/maps_index.json writer, module docstring.
- Runtime: same as ticket 01 (direct suite command; `just` crashes in this sandbox; no
  network).
- The regional spec's mandated copy of the runner's scoring lines is superseded by the
  seam (spec, Further Notes) — no code change here: future consumers call score_rows
  directly.
- Resolved (implementer, ticket 02): runner.py now reads split → bank → score → write —
  BOTH scoring branches collapsed to the identical one-liner
  `recs[bucket] = score_rows(rows, root, extractor, bank, cfg, poc)` (global branch keeps
  crop-fallback filling + MemoryBank.fit via the loader helper, tiled branch keeps the
  tiled pool fit loop verbatim); the `canvas[::4, ::4]` slice moved into the maps-sample
  writer (tiled entries downsampled there, global entries the full map, float16, same
  `random.Random(42)` keep_maps sampling); the module docstring's latency paragraph is
  now a pointer to the scoring module (the unified forward + k-NN + map-aggregation
  scope, prep excluded, first scored image of a bucket = warmup NaN); dead imports
  pruned (`torch.nn.functional as F`, `scipy.ndimage`, the transitional
  `_score_image_tiled` alias — runner imports `score_rows`); run()/run_design()
  signatures, config.json keys and metrics.json untouched; verify_restore.py and
  evaluation.py untouched. New `tests/test_runner_artifacts.py`: 2 characterization
  tests running `runner.run()` end to end on CPU (fake block-mean extractor swapped in
  through the runner's own `PatchFeatureExtractor` name, 7 tiny gray PNGs, 2+2+2+1
  manifest rows, temp dirs) asserting the artifacts against a `score_rows` recomputation
  on the reloaded bank — scores.csv exact columns + exact score values, maps.npz
  float16 content (tiled = canvas[::4,::4], global = full map) + maps_index.json +
  config.json key set, first scored image of every bucket NaN latency; both tests were
  green against the PRE-migration code first, then kept green through the migration.
  Suite: `/home/matteopiras/miniconda3/envs/anomaly-poc/bin/python tests/mini_pytest.py
  tests` — baseline 19 passed / 0 failed; after migration 21 passed / 0 failed (19 prior
  + 2 new); `import runner, scoring, tiling` clean; `python -m py_compile
  verify_restore.py` clean.
- Handoff note (main session): the implementer subagent completed the implementation and
  the suite green but could not `git commit` from its worktree (sandbox mounts `.git`
  read-only for non-allow-ruled git commands there); the main session verified the suite
  (21 passed / 0 failed) and completed the commits from the main checkout on this branch.
