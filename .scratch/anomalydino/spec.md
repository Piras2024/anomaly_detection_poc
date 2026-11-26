# Spec — AnomalyDINO as a backbone/aggregation experiment

Status: needs-triage

Derived from the discussion on whether to try AnomalyDINO (Damm et al., "AnomalyDINO:
Boosting Patch-based Few-shot Anomaly Detection with DINOv2", WACV 2025,
arXiv 2405.14529) in the Area1 PatchCore POC.

## Problem Statement

PatchCore c5r (WRN50-2, layer2+layer3, 448 px, rotation) is far from go/no-go: AUROC
0.772, recall bave 0.022. The pixel baseline on BORDI (margin 220, native resolution)
reaches AUROC 0.953 bave / 0.945 ammaccatura / 0.974 graffio, so the defect signal
exists. The patchcore-regionale diagnosis is that at 448 px the bave signal sits below
the layer stride (an input problem, not a model problem), and that the max aggregator is
fragile (bave p50 125.4 < good p99 142.4 → recall bave @FPR 2 % = 0.407 in the
baseline).

AnomalyDINO is PatchCore-like: DINOv2 patch features, k-NN against a bank of good
patches (cosine distance), image score = mean of the top 1 % patch distances, optional
foreground masking. It changes two things that matter here — the backbone and the
aggregator — and leaves the input-resolution problem where it is.

## Expectations (to be falsified, not assumed)

- **Bave:** no gain expected at 448 px. DINOv2 ViT-S/14 has a 14 px patch versus stride 8
  for layer2, so at equal input the grid is coarser. Bave can only emerge in tiled/native
  resolution (stage B), compared against the baseline BORDI.
- **Graffio / ammaccatura:** the most plausible gain, since DINOv2 features are often more
  discriminative on semantic-ish defects.
- **Aggregator:** the top-1 % mean may fix part of the max fragility on its own,
  independently of the backbone.
- **Foreground masking:** AnomalyDINO's generic PCA mask is not adopted — the regions
  (Faccia / Anello / Bordino, satellite holes excluded) are already more precise.
- **Coreset cost:** feature dim 384 (ViT-S) / 768 (ViT-B) vs 1536 makes both FPS and
  sequential coreset cheaper.

## Solution

Three incremental steps, each gated by the previous one's result. Every step reports the
usual table (AUROC diagnostic; recall per family and FPR at the official rank-rule
threshold, plus the quantile rule) with c5r and baseline BORDI comparison rows.

1. Top-1 % mean aggregator on the existing WRN anomaly maps (near-zero cost).
2. DINOv2 ViT-S/14 backbone, global path at 448 px (stage A).
3. Only if step 2 is promising: DINOv2 on the tiled native path (stage B, tiles multiple
   of 14, e.g. 518).

## Out of scope

- AnomalyDINO's own foreground masking, zero-shot/few-shot protocol and its augmentation.
- Changing the go/no-go criteria or the threshold rules.
- Making DINOv2 the default backbone: that is decided by the go/no-go verdict afterwards.

## Tickets

- `issues/01-topk-mean-aggregator.md`
- `issues/02-dinov2-global.md`
- `issues/03-dinov2-tiled.md`
