# 03: Merged Manifest builder (pure function, loud asserts)

**What to build:** As a POC operator, I want a pure DataFrame-in/DataFrame-out builder
in the module that owns the Manifest and bucket selection, that takes the
framing-augmented manifest and returns a pseudo-condition manifest: the in-POC rows of
both conditions copied with condition `merged` and rewritten split fields — no file
moved, nothing written to disk. Val-good comes from explicit tray names (seed-
independent, documented): forate = AR230524155335 + AR230505145703 (263 good);
non_forate = AR230524155335, AR230613095134, AR231025104259, AR231025122859 +
AR230524153008 (397 good). All other good go to train with frame-clipped excluded
(prep-time rule unchanged). Scraps are split per-image 50/50 between val and test,
stratified by condition × defect tag with seed 42 and deterministic sampling
(groupby + sample with a fixed random state); defect tags keep driving the
stratification only. Borderline stays in the gray bucket. The builder asserts the
expected bucket counts loudly so a routing mistake cannot pass silently.

**Blocked by:** 01 (bucket-count verification flows through the extended selection).

**Status:** ready-for-agent

- [ ] Expected counts asserted in the builder (train-good 989, val-good 660 = 263+397,
      val-anomaly 151, test 151, gray 41 — scraps total 302 split 50/50)
- [ ] Deterministic at seed 42: same manifest in, same rows out, every time
- [ ] No-tray-straddle invariant among good: no tray appears in both train and val
- [ ] Val-good exactly the five (distinct) explicit tray names; all other good in train;
      frame-clipped good never in train
- [ ] Scrap stratification proportional per condition × defect tag (bave/ammaccatura/
      graffio/untagged each ~50/50 within rounding), condition × tag preserved
- [ ] Anomalies straddling val/test are fine (bank never sees scraps); good never straddle
- [ ] Crop/framing columns copied through unchanged (merged rows score with their
      source condition's measured crop)
- [ ] Tests on synthetic framing-augmented manifests (same style as the intake tests):
      counts, determinism, invariants; full suite green via `just test`
