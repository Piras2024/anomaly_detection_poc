# 02: DINOv2 ViT-S/14 backbone on the global path (stage A, 448 px)

**What to build:** a DINOv2 patch-feature extractor beside `PatchFeatureExtractor`, with
the same contract (input batch → feature map B×D×H×W) so fit, coreset and scoring stay
untouched. Patch tokens from the last block (registers/CLS dropped), reshaped to the
patch grid; input size a multiple of 14 (448 = 32 × 14). The backbone is selected by the
bank recipe (`backbone` already in the recipe; `layers` has no meaning for a ViT and must
be recorded explicitly, e.g. the block index, so two DINOv2 banks with different blocks
never collide in the bank cache). k-NN distance: evaluate both euclidean on L2-normalized
features (equivalent ranking to cosine) and the current raw euclidean. Image score: the
aggregator winning ticket 01.

**Blocked by:** 01

**Status:** needs-triage

- [ ] Extractor loads DINOv2 ViT-S/14 frozen (torch.hub or timm), eval mode, no grad
- [ ] Same output contract as the WRN extractor; feature dim 384 recorded in the recipe
- [ ] Bank recipe distinguishes DINOv2 banks (backbone + block + normalization);
      `load_bank` with a WRN expected recipe refuses a DINOv2 bank (test)
- [ ] Optional L2 normalization of features before bank/k-NN, a recipe field
- [ ] Runner variant `dinov2_s14_448` (rotation as c5r) runs end to end on forate
- [ ] Result table vs c5r (same aggregator), per family, rank and quantile thresholds;
      latency per image reported
- [ ] Verdict under `## Answer`: gain on graffio/ammaccatura? Decide whether 03 is worth it
      (suggested gate: AUROC +0.05 on at least one family vs c5r, as in patchcore-regionale)
