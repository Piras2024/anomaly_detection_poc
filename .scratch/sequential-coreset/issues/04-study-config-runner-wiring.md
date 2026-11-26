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

**Status:** ready-for-agent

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
