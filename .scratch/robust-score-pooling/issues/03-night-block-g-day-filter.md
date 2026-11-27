# 03: Night plan block G — three robust pools × champion configs; `condition:block` day filter; summary pool columns

**What to build:** The night plan's block G becomes the three robust pools on the
champion config of each condition, and the night runner accepts `condition:block`
arguments so a single block runs same-day for one condition.

- PLAN block G: entries {`topk100` (`score_pool="topk"`, `score_topk=100`), `toppct`
  (`score_pool="toppct"`), `reweight` (`score_pool="reweight"`)} × {c6 (layer1+2,
  768, sequential 4096 e5), c4g1024 (layer2+3, 1024, sequential 8192 e5)} — six
  entries; the `p99` entry is REMOVED; G stays after E and BEFORE the long-epoch F
  block, so a deadline skip hits the least valuable entries first. All G entries are
  rescore-only with cached banks: c6 entries reuse the seq(4096) poc (existing
  topk100 entry keeps its poc as-is), c4g1024 entries reuse the seq(8192) poc —
  same coreset recipes as block B, so banks hit the cache.
- `condition:block` filter: `python night_run.py forate:G` runs only the entries of
  labelled block G for forate; bare conditions (`forate`, `non_forate`) keep working
  exactly as today; multiple args stay allowed in the order given. A day run writes
  its own runs and summary like any night run.
- Summary columns: the night summary appends `score_toppct` from each run's config
  next to the existing coreset/sigma/`score_pool`/`score_topk` columns (config.json
  of new runs serializes the full poc dict, so the column flows automatically once
  the key exists).
- Import-safety refactor for testability: move the module-level side effects
  (manifest read, framing.ensure, the run loop, the summary write) into a `main()`
  guarded by `if __name__ == "__main__"`, so the plan constants, the arg parsing and
  the block selection are importable for unit tests; CLI behavior identical.
- Tests: pure unit tests for the `condition:block` arg parsing (`forate:G` →
  condition `forate`, block `G`; bare `forate` → whole condition) and block
  selection (only G's entries selected, plan order preserved, both conditions
  covered when bare). No GPU, no end-to-end run — the day run `forate:G` is the
  real-data verification.

**Blocked by:** 01 (the summary column reads `score_toppct` from run configs, which
only exists once ticket 01 lands). Not blocked by 02 for editing: the reweight PLAN
entries are pool names, runnable only once 02 merges — merge order into the
integration branch keeps the branch consistent.

**Status:** ready-for-agent

- [ ] Block G: six entries ({topk100, toppct, reweight} × {c6 seq4k, c4g1024
      seq8k}), p99 entry gone, G between E and F
- [ ] `condition:block` args accepted (e.g. `forate:G`); bare conditions unchanged
- [ ] Night summary carries `score_toppct` next to the existing pool/coreset columns
- [ ] night_run.py import-safe (side effects under a main guard); parse/selection
      unit-tested
- [ ] Full suite green via the mini_pytest runner
