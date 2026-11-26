# 04: study configuration + runner wiring — mode constants, tiled guard, sweep-ready

**What to build:** coreset mode, size and epoch cap live as study-level
constants next to the existing coreset ratio and pool guards
(`coreset_mode` default "fps", `coreset_size` default 4096, `coreset_epochs`
default 5), so sweeping them is a matter of passing a modified study
configuration into the experiment runner — experiment-design entries and their
validation stay untouched and prep-only. The run builds the bank recipe from
the study constants, so the bank cache key changes automatically when the
mode/size/epochs change and stale banks can never be reused. A tiled
experiment combined with the sequential mode fails loudly (not-implemented)
before any fitting work — never a silent FPS fallback masquerading as
sequential — until the tiled loop is taught to feed the same builder seam
(step 2 of the rollout). A sequential global experiment runs end to end
through the runner: cached bank keyed on the full recipe, scores, metrics and
artifacts exactly as FPS runs produce them, with the sequential meta counters
visible in the bank meta. FPS remains the default mode, so no existing
experiment changes behavior; the go/no-go non-inferiority comparison that may
flip the default is an experiment-matrix run on real data, not part of this
ticket.

**Blocked by:** 02 (recipe schema growth), 03 (global fit dispatch).

**Status:** resolved

- [ ] The three study constants exist with the canonical defaults beside the
      existing ratio/pool-guard constants
- [ ] The run's bank recipe carries the study constants; two study
      configurations differing in mode, size or epochs resolve to different
      bank cache paths (auto-invalidation, no manual cleanup)
- [ ] Tiled + sequential fails loudly (not-implemented) before any fitting;
      FPS tiled experiments unchanged
- [ ] A sequential global experiment runs end to end through the runner
      (fit → save → load → score → metrics) with the sequential counters in
      the bank meta and nothing else drifted
- [ ] Experiment-design validation untouched; design entries stay prep-only
- [ ] CPU-only tests in the runner-artifact style (fake extractor, tiny
      synthetic images, no dataset tree, no GPU)

## Answer

`PocConfig` grows the three study constants beside the ratio/pool guards
(`coreset_mode="fps"`, `coreset_size=4096`, `coreset_epochs=5`; commit 462e14b
on sc/04-runner-wiring) and `runner.run` passes them into `bank_recipe`, so the
bank cache key (which hashes the full recipe) changes with any of them and the
sequential counters land in the bank meta through the ticket-03 fit dispatch.
A new `check_coreset_mode(name, cfg, poc)` fails loudly before any fitting:
`NotImplementedError` for a tiling entry in sequential mode (until step 2
teaches the tiled loop to feed the builder) and `ValueError` for an unknown
mode (which would otherwise null the pool knobs and fall through to FPS). It
runs at the top of `run` (before the run dir or banks dir is created) and over
every entry in `run_design` before any stamped run dir exists.
`validate_design`/`DESIGN_KEYS` untouched — design entries stay prep-only; the
FPS tiled loop is byte-for-byte unchanged. Sweep by passing modified
`PocConfig`s (e.g. `PocConfig(coreset_mode="sequential", coreset_size=2048)`)
to `run_design`; the notebook's `POC = PocConfig(...)` cell needs no change.
Covered by tests/test_runner_coreset_mode.py (8 CPU-only runner-artifact-style
tests: FPS defaults, default run = FPS bank, sequential global run end to end
matching the scoring seam with builder counters and null pool keys, cache
reuse, mode/size/epochs -> distinct bank paths, tiled+sequential raising
before any run/banks dir via `run` and `run_design`, unknown mode rejected);
`run_once` in test_runner_artifacts.py takes an optional `poc`/`run_name`.
Full suite 46 passed / 0 failed (pytest and mini_pytest).
