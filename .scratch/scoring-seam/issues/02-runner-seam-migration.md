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

**Status:** ready-for-agent

- [ ] Both scoring branches collapse to one score_rows call per bucket; the global inline
      loop and the tiled record loop are deleted from runner.py
- [ ] Runner keeps: row splitting, crop-fallback filling (global branch), bank fit/load
      (global MemoryBank.fit + tiled pool loop), bucket looping, artifact writing,
      metrics; run()/run_design() signatures unchanged; config.json unchanged
- [ ] Artifacts unchanged: scores.csv columns (score values equal for same cfg + bank);
      maps.npz/maps_index.json content identical to the current implementation (tiled
      entries canvas[::4,::4], global entries the full map; float16; same deterministic
      sample); metrics.json shape
- [ ] runner.py + tiling.py docstrings updated (latency/warmup rule owned by the scoring
      module); no dead imports in runner.py (F, ndimage, score_image_tiled, … pruned)
- [ ] verify_restore.py and evaluation.py untouched
- [ ] Full suite green via the direct command (see Comments); `import runner` clean;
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
