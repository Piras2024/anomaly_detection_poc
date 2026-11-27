# 01: Bucket selection honors val-marked scraps (backward-compatible extension)

**What to build:** As a maintainer, I want the study's bucket selection to route a scrap
marked `split=val` into the val bucket, with every other scrap keeping its current
destination (test), so that a future pseudo-condition can split scraps between val and
test without touching the selection again. Existing manifests (scraps already marked
test) must produce byte-identical buckets as before the change: the default stays test,
and only an explicit `val` mark reroutes a scrap to val. Nothing else moves: good
splits, gray routing, frame-clipped exclusion and the fallback-crop behavior stay
exactly as they are. The runner and night pipeline are not modified.

**Blocked by:** None (can start immediately).

**Status:** ready-for-agent

- [ ] A scrap marked `split=val` lands in the val bucket (black-box: `split_rows` in/out)
- [ ] Scraps without an explicit val mark (split=test or any other mark) keep flowing to test
- [ ] A manifest shaped like the existing study manifests produces the same buckets as
      before the change (backward compatibility, bit-for-bit semantics)
- [ ] Val bucket may now contain both val-good and val-marked scraps; all other selection
      rules (good split routing, gray, frame-clipped, fallback-crop warning) unchanged
- [ ] Tests added alongside the existing intake tests (same style: synthetic manifest
      CSV in a temp dir, black-box through the split_rows seam); full suite green via
      `just test` (env: `/home/matteopiras/miniconda3/envs/anomaly-poc/bin/python`)
