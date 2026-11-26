# 03: DINOv2 on the tiled native-resolution path (stage B)

**What to build:** run the ticket-02 extractor through the existing tiling path at native
resolution, with tile size a multiple of 14 (e.g. 518, stride chosen to keep ~25 %
overlap as today's 512/384). Regional scoring (Faccia / Anello / Bordino) and the winning
aggregator. This is the only place where bave can be expected to emerge; the reference is
the baseline BORDI (AUROC bave 0.953, recall@2 % 0.407), not c5r.

**Blocked by:** 02 (and its verdict being positive)

**Status:** needs-triage

- [ ] Tiling accepts 14-multiple tiles for the DINOv2 extractor; tile geometry in the recipe
- [ ] Fit with the sequential coreset (no patch pool); bank size and fit time reported
- [ ] VRAM/latency per image measured (attention cost grows with tokens² per tile)
- [ ] Result table vs baseline BORDI and vs tiled WRN if available, per family,
      rank and quantile thresholds, go/no-go verdict per criterion
- [ ] Verdict under `## Answer`: does DINOv2 beat the pixel baseline on bave?
