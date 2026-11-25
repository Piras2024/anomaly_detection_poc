# Anomaly Detection Feasibility Study — PatchCore POC
**Project:** Area1 visual inspection (drilled / non-drilled pieces)
**Date compiled:** 2026-11-23
**Status:** study notes + POC plan, ready to execute
**Rev 2 (2026-11-24):** added piece framing analysis — centered circular piece, background margin, crop lever (§1, §3.3, §4, §5, §6, §7, §8)
**Rev 3 (2026-11-24):** POC implemented as flat Python modules (`framing`/`patchcore`/`tiling`/`runner`/`evaluation`/`plots`) + interface-only `run_experiments.ipynb` (replaces the exploratory notebook for running experiments); memory-bank coverage analysis vs the paper's r = 10% — effective ~1–2.9% and its implications (§4.1)
**Rev 4 (2026-11-24):** `forate` round-1 results for c1–c4 in §4.2 (c5 in flight, c6 queued); experiment matrix updated to the implemented runner configs (c4 = crop+tiling, new c6 = crop+stride-4)

---

## 1. Dataset audit (as found in this repo)

| Split | Folder | Images | Notes |
|---|---|---|---|
| **Good (normal)** | `Immagini buone/Area1-Forate` | **693** | drilled pieces |
| | `Immagini buone/Area 1-Non forate` | **990** | non-drilled pieces |
| | `↳ scarti leggeri considerati buoni` | 8 | borderline light-scraps kept as good |
| **Scrap (anomalies)** | `Immagini scarto/Area1-Forate` | **186** | defect tag in filename |
| | `Immagini scarto/Area1_NON forate` | **130** | mostly untagged |

**Total: 1,999 images, ~4.4 GB, 2592×1944 PNG, 8-bit grayscale.**
Consistent format across all folders → single camera/station (`Area1`).

### Defect taxonomy (parsed from filename suffixes)

| Tag | Meaning | Forate | Non forate |
|---|---|---|---|
| `bave` / `bava` | burrs | ~85 | — |
| `ammaccatura/e` | dents | ~59 | ~18 |
| `graffio/i` | scratches | ~27 | ~6 |
| `scalino` | step/ledge | — | 5 |
| `centrali` | (unclear — ask QA) | 4 | 1 |
| untagged | real scraps, no label | few | ~100 |
| `dubbio/dubbia`, `buono/buona` | **label noise** in scrap folder | ~6 | — |

`bave` = **45% of tagged forate scraps** and is the class most at risk from low resolution (small defects near hole edges).

### Filename convention (free metadata source)
```
ADRC_AUTO_TrayAR{batch}_Pos{N}_Area1_Res{code}_Scc{n}_{timestamp}[_defect].PNG
```
- `TrayAR…` → production batch → use for **stratified splits** (one tray never straddles train/val).
- `ResG…_Scc0` vs `ResB…_Scc6/7` → machine vision result codes. ⚠️ Some `ResB` images sit in the *good* folder → reconcile codes with QA before trusting folder labels.
- `scarti leggeri considerati buoni` (8 imgs) → **borderline bucket**, keep separate from train/test-good.

### Framing (piece does not fill the frame)
The subject — a metallic **circular piece** — is **centered** and does **not** occupy the full 2592×1944 frame; there is a background margin (fixture/tray) around it.
Consequences: (1) the piece can be cropped out → resolution and compute levers in §3 get cheaper; (2) the memory bank would otherwise store large amounts of background patches; (3) must verify whether any image has the piece **clipped by the frame border** (positioning error).

---

## 2. Is PatchCore the right choice? — Yes, with two adaptations

PatchCore (Roth et al., CVPR 2022, arXiv:2106.08265): frozen pretrained backbone extracts patch embeddings from **normal images only** → coreset-subsampled memory bank → test patch scored by k-NN distance to the bank → image-level anomaly score + pixel-level heatmap.

Why it fits:
- Trains on good images only — no defect annotations, no masks (we have none).
- Detects **unseen defect types** (untagged non-forate scraps; future unknown modes).
- Hundreds/thousands of normal images is its ideal regime (1,683 available).
- Localization heatmaps → explainability for QA even without pixel GT.

### Mandatory adaptation 1 — one model per piece condition
Drilled and non-drilled pieces are geometrically different; hole/missing-hole is the largest "anomaly" between them. Mixing both in one memory bank dilutes sensitivity and confuses heatmaps.
→ Train **`patchcore_forate`** (693 good) and **`patchcore_non_forate`** (990 good). Route by production condition at inference (open question #1 below).

### Mandatory adaptation 2 — resolution strategy (see §3)
2592×1944 downscaled to standard 224–448 px inputs shrinks a `bava` below the detection floor. Resolution is the **#1 technical variable** of this POC.

---

## 3. Resolution strategy — full analysis

### 3.1 How many pixels does a PatchCore "patch" see?
Backbone `layer2` (stride 8): every patch embedding summarizes ~8×8 px of the **model input**, not the original image.

| | Original 2592×1944 | Resized 448 | Resized 768 |
|---|---|---|---|
| Downscale factor | 1× | **5.8×** | 3.4× |
| A 50 px burr becomes | 50 px | ~9 px | ~15 px |
| Coverage at stride 8 | ~6 cells | **~1 cell** | ~2 cells |

A burr influencing one feature-map cell gets an embedding computed as "defect + mostly normal background" → its k-NN distance to the normal bank stays low → **diluted below the detection floor in feature space**.

**Rule of thumb:** anomaly must span **≥ 2–3 stride cells (≥ ~16–24 px at model input)**.
Inverted for our data: at 448 input, a defect must be ≥ ~90–140 px in the original image.
(Piece-centric crop — Lever 0 in §3.3 — shrinks these thresholds by the crop factor; the full-frame numbers are the conservative bound.)
→ **First POC action: measure bounding-box size of 20–30 `bave` defects.** If they're 20–60 px, 448 is already ruled out before training anything.

### 3.2 "Is there no backbone that supports larger resolution?" — wrong frame
**All CNN backbones (ResNet/WRN/ConvNeXt…) accept any input resolution** — they're fully convolutional. The constraints around the backbone are:

1. **Pretraining distribution**: weights learned on 224×224 ImageNet crops. Quality plateaus around 768–1024 input, then degrades while compute grows quadratically.
2. **Memory bank economics**: patches/image scale quadratically.

| Model input | layer2 map (stride 8) | Patches/image | Feature-extraction cost |
|---|---|---|---|
| 448×448 | 56×56 | ~3.1k | 1× |
| 768×768 | 96×96 | ~9.2k | ~3× |
| 1024×768 (our aspect) | 128×96 | ~12.3k | ~4.4× |
| 2592×1944 (native) | 324×243 | **~78.7k** | ~30× |

3. **Receptive-field dilution** at native res: stride-8 cells cover ~8 real px of context; pretrained features stop aggregating useful context.

### 3.3 The levers (in increasing order of value)

**Lever 0 — piece-centric crop before any resize (new, cheapest, do first):**
The piece is centered with background margin around it (§1). Cropping to the piece bounding box (+ safety margin ≥ measured position jitter) before resize:
- multiplies effective defect resolution by (full-frame diagonal / piece bbox diagonal) at zero model cost;
- keeps background out of the memory bank (protects the FPR ≤ 2% budget from fixture jitter/shadows);
- cuts tile count in Lever 3 proportionally to the removed area.

Strategy: **fixed crop** if framing is repeatable (measure center-offset distribution across `Pos` series first); content-aware crop (threshold + largest contour) only as fallback.
Guardrail: margin must absorb jitter + largest expected defect, or border defects get clipped.

**Lever 1 — layer choice, not backbone choice (most overlooked):**
`layers=(layer2, layer3)` → `(layer1, layer2)` drops effective stride 8 → **4**, doubling spatial detail at the same input size. Cost: 4× more patch cells. One line in anomalib.

**Lever 2 — bounded input size:** 448 → 768 is the sweet spot (pixel gain, features still near pretraining distribution, ~3× cost).

**Lever 3 — tiling (the industrial-standard answer):**
Each 512×512 tile sits inside the pretraining distribution, defects keep native pixel density, per-pass compute bounded, memory bank small. Native-resolution *coverage* without native-resolution *cost*.

- Tiles 512×512, stride 384 (25% overlap) → ~30–40 tiles/image.
- Overlap ensures a border-straddling defect is fully inside at least one tile.
- Image score = **max over tiles** (or top-k mean to damp noise).
- One threshold knob in production: set tile-level threshold so aggregated score keeps FPR ≤ 2% on validation-good.
- Memory bank built from tiles of good images; background tiles are harmless (normal embeddings). Fixed-fixture framing (`Pos` naming) → can skip empty tiles.
- Heatmaps: stitch per-tile anomaly maps back to full canvas.
- Anomalib: current `PatchcoreModel` has internal `Tiler` support (`self.tiler` + `tile`/`untile` around feature extraction). Only the aggregation + threshold wrapper is custom code (~100 lines).

**Backbone-level options (de-prioritized):**
- HRNet (high-res representations, in timm) — real high-res architecture but changes stride semantics, not validated with PatchCore's pipeline → future work.
- Stride-modified stems — same.
- **DINOv2 patch features** (AnomalyDINO line of work): token count scales with resolution, strong industrial AD features — different *method*, not a PatchCore backbone → future work / plan B.

### 3.4 Backbones — what PatchCore/anomalib supports
WRN-50-2 is the **default**, not the only option. The paper itself ablated:

| Backbone | MVTec image AUROC | Cost @224 |
|---|---|---|
| ResNet-34 | ~98.9% | 3.6 GFLOPs |
| ResNet-50 | ~99.0% | 4.1 GFLOPs |
| **WideResNet-50-2** | ~99.1% | 11.4 GFLOPs — best trade-off |
| CaiT-M48 | ~99.6% | ~16× WRN-50 — not production-viable |

Anomalib `Patchcore` resolves `backbone` via **timm** (`TimmFeatureExtractor`), so any timm model with spatial intermediate stages works. Requirements: timm name, `pre_trained=True` (ImageNet — always keep it), `layers` matching named stages. ViT/CaiT token-based backbones don't match PatchCore's multi-scale CNN logic → exclude.

Shortlist for the POC: `wide_resnet50_2` (default), `resnet18`/`resnet34` (CPU latency), `convnext_small` or `efficientnetv2_s` (accuracy upside on texture-like defects).

---

## 4. POC pipeline

**POC pipeline:** raw folders → **dataset preparation** (parse filenames, MVTec layout, manifest) → **two PatchCore models** (`forate` and `non_forate`, each trained on 80% of its good images) → **evaluation** (20% held-out good = FPR check; all scraps = recall/AUROC) → **report** (AUROC, F1-max, recall@FPR ≤ 2% per defect type, heatmaps, latency CPU/GPU).

**Splits (per condition):** 80% good → memory bank · 20% good → validation-good (FPR measurement) · all scraps → test only · borderline bucket (`scarti leggeri`, `dubbio`, `buono`) → separate gray-zone eval. Stratify by tray batch.

**Experiment matrix (as implemented in `runner.py`; everything else fixed: splits, backbone WRN-50, coreset 0.1, threshold rule). Where a config uses the crop, it is applied identically in training and inference — a pipeline property, not a trained parameter:**

| Config | Input | `layers` | Crop | What it isolates |
|---|---|---|---|---|
| c1 | Global 448 | layer2+layer3 (stride 8) | — | baseline |
| c2 | Global 768 | layer2+layer3 | — | raw-pixel effect |
| c3 | Global 768 | layer1+layer2 (stride 4) | — | stride effect at fixed cost |
| c4 | Tiles 512, stride 384 (native) | layer2+layer3 | ✓ | native-scale patches, bounded compute |
| c5 | Global 768 | layer2+layer3 | ✓ | crop effect vs c2 (isolates Lever 0) |
| c6 | Global 768 | layer1+layer2 | ✓ | crop × stride interaction |

Changes vs the planned matrix: tiling (c4) runs **on the cropped piece**, and c6 was added so Levers 0 and 1 can also be read jointly. c5 vs c2 quantifies the crop gain; if c5 alone meets `bave` recall, tiling becomes unnecessary; if c3 matches c4 on `bave` recall → ship single-pass; if only tiling catches burrs → tiling mandatory and its latency feeds the go/no-go. Optional hybrid (global 448 first gate + zoomed second pass on top-k region) stays on the shelf pending c5/c6.

### 4.1 Memory-bank coverage — deviation from the paper's r = 10%

The paper's coreset ratio applies to the **full patch set** of the training images (bank = 10% of all patches). The POC implementation subsamples in two stages — per-image uniform-grid patch subsample into a bounded pool (500k patches, `pool_max_gpu`), then greedy coreset at `coreset_ratio = 0.1` **of the pool** — so effective coverage is nested, ~10% × ~10%:

| config | full patch set (`forate` train) | pool | bank | effective coverage |
|---|---|---|---|---|
| c1 (448 px) | ~1.7 M | 500 k | 50 k | ~2.9% |
| c2/c5/c6 (768 px) | ~5.1 M | 500 k | 50 k | ~1.0% |

- **Why**: the paper-faithful r = 10% at 768 px is infeasible on POC hardware — bank ≈ 510 k patches (~160 ms/img scoring, ~3 GB bank files) and greedy coreset over a 5.1 M pool (~510k selection steps × 5.1M distance scans) is computationally out of reach. The pool bound is what makes greedy coreset tractable, not just a VRAM guard.
- **Headroom from the paper's own ablation**: performance degrades only marginally down to r = 1% on MVTec. The POC operates exactly at that floor (1% at 768 px, 2.9% at 448 px) — defensible, but not in the flat region of the curve. This deviation is baked into all POC results so far (both notebook rounds), so comparability holds.
- **Knobs** (each setting produces its own hash-keyed bank under `poc_output/banks/`, so variants A/B cleanly via `summary.csv`; scoring latency and bank file size grow ∝ bank size): `coreset_ratio = 0.2` → ~2% coverage at 2× latency; `pool_max_gpu = 1_000_000` + `coreset_ratio = 0.2` → ~4% at 4× latency (VRAM-tight at 768 px).
- **Decision rule**: bank coverage is a *false-positive* lever (under-covered banks → false alarms on unseen-but-normal variation), **not** a recall lever for undersized defects — `bave` recall is governed by resolution (§3). Confirmed so far: all FPs sit at the same 2.35% across c1–c4 (§4.2). Raise coverage only if the heatmap contact sheet shows false positives on normal-variation regions.
- **Operational note**: the pool bound is deterministic (fixed fraction of *total* VRAM, `pool_cap` in `patchcore.py`) so a bank key fully describes its content; refit only with an otherwise idle GPU. Banks are cached and keyed by config + training files, so fits are rare.

### 4.2 Results — `forate` round 1 (2026-11-24)

Threshold = (1 − FPR target) quantile of validation-good scores (n = 213). Empirical FPR is **2.35% (5/213) on every config** — a quantile-convention artifact sitting slightly above the 2% target; recheck next round. Runs live in `poc_output/runs/20261124_16*/` (per-image `scores.csv` + `metrics.json`); rebuild this table with `evaluation.summary_table`.

| Config | AUROC | F1-max | `bave` (n=91) | `ammaccatura` (n=59) | `graffio` (n=27) | median latency |
|---|---|---|---|---|---|---|
| c1 448 baseline | **0.818** | **0.757** | 0.044 | 0.119 | 0.370 | 43 ms |
| c2 768 | 0.707 | 0.645 | 0.000 | 0.203 | 0.148 | 128 ms |
| c3 768 stride-4 | 0.590 | 0.618 | 0.044 | 0.305 | 0.222 | 255 ms |
| c4 tiles+crop | 0.718 | 0.660 | **0.088** | **0.492** | **0.333** | 1451 ms |
| c5 768+crop | *in flight* (`20261124_161940_forate_c5`, bank fitting at time of writing) | | | | | |
| c6 768+crop+stride-4 | *not started* | | | | | |

Readings (all configs are far from the go/no-go bar — AUROC ≥ 0.95, recall ≥ 90% @ FPR ≤ 2%):

- **Resolution without crop hurts** (c2 < c1 on AUROC, F1 and `graffio` recall, `bave` drops to 0): 768 px raw pixels move features off the pretraining distribution faster than the extra detail helps. Confirms the lever order — crop (Lever 0) before size (Lever 2); c5 vs c2 will quantify the crop gain.
- **Stride-4 alone doesn't fix it** (c3): dent recall improves (+0.10 vs c2) but AUROC collapses to 0.59 — layer1 features at 768 px are even further off-distribution.
- **Tiling + crop is the best recall so far** (c4): leads every defect family (dents 49%, scratches 33%, burrs 8.8%) at 10× single-pass latency. Even so `bave` recall 8.8% ≪ 90% → resolution levers alone don't rescue burrs; the heatmap contact sheet (next round) must show whether burr patches score high locally but lose to aggregation/threshold, or are absent from the feature space entirely (→ §3.1 detection floor, plan B AnomalyDINO).
- **FPR is identical across configs** (2.35%) → bank coverage (§4.1) is not yet the limiting factor; recall is.
- **Decision-logic status**: "cheapest config meeting the criteria" currently selects nothing — no config is shippable, c1 stays best-ranked. Re-rank after c5/c6; if c5 ≥ c4 on `bave` recall, tiling is out on latency.
- **Gray zone** (17 borderline imgs): c4 flags 2/17 including the `dubbia` one — directionally right; read per config from `scores.csv`.

**Go/no-go criteria (defaults, to confirm with QA):**
- Image AUROC ≥ 0.95 per condition
- Recall ≥ 90% per defect family (`bave`, `ammaccatura`, `graffio`) at **FPR ≤ 2%** on validation-good
- Heatmap localizes defect in ≥ 80% of true positives (manual review, ~50 sampled images)
- Inference latency compatible with line rate (measure; coreset ratio controls bank size)

---

## 5. POC implementation plan

Three small scripts, to be implemented when the POC starts:

1. **Dataset preparation script** — reads the raw folder tree, parses defect tags and tray batch from filenames, and materializes the MVTec-style layout anomalib expects (per condition: `train/good`, `validation/good`, `test/<defect>`, `test/anomaly`, plus a `borderline/` bucket). Good-image splits are stratified by tray so one tray never straddles train/val. Also emits a `manifest.csv` (condition, subset, defect, original filename, new path) that all later analysis joins against. It also measures and records per image: piece bounding box (content bbox via simple thresholding), the crop rectangle applied (Lever 0), and a `frame_clipped` flag when the content bbox touches the frame border (positioning errors → report to QA, exclude from training-good, evaluate separately). Raw folders are copied, never modified.
2. **Training/evaluation script** — anomalib `Folder` datamodule per condition (validation-good used both for FPR measurement and as part of the test set; tagged defect folders picked up automatically as test anomalies), one `Patchcore` instance per (condition × experiment-matrix config) from §4, engine fit + test producing per-image scores and heatmaps. OpenVINO export once the winning config is chosen.
3. **Evaluation script** — joins anomalib test output with `manifest.csv` and produces: per-defect-type recall at the threshold keeping FPR ≤ 2% on validation-good; recall@FPR curve; image AUROC / F1-max; latency per image (100 warm images, CPU vs GPU, per config); heatmap contact sheet (50 sampled scraps) for the manual localization review.

---

## 6. Risks

| Risk | Impact | Mitigation |
|---|---|---|
| Small defects (`bave`) lost at low resolution | High | Resolution sweep + stride lever + tiling fallback |
| Mixed conditions dilute memory bank | High | Two models per condition |
| Background jitter pollutes memory bank → false alarms | High | Piece-centric crop (Lever 0); fixed framing verified from `Pos` series |
| Aggressive crop clips defects at piece border | Medium | Margin ≥ jitter + max defect radius; checked in the bbox measurement and heatmap review |
| Label noise (`buono` in scrap, `ResB` in good, borderline) | Medium | `borderline/` bucket, report separately, reconcile codes with QA |
| FPR on good product (business cost of false alarms) | High | 20% held-out good, threshold at FPR ≤ 2%, not F1-max |
| No pixel GT for localization claims | Low | Qualitative heatmap review protocol |
| CPU-only inference latency | Medium | coreset ratio ↓ / backbone ↓ / tiling measured in study |

---

## 7. Open questions (ask before/while running the POC)

1. Is the piece condition (drilled / non-drilled) known at inference time, or do we need to classify it first?
2. What line rate / latency budget must inference meet?
3. Which error is costlier in QA terms — missed scrap or false alarm?
4. Meaning of `ResG/ResB` and `Scc` filename codes → reconcile with folder labels.
5. What is `centrali` (defect tag, 5 occurrences)?
6. Target deployment hardware (edge box? existing PC? GPU available?).
7. Is the framing fixed by the fixture (same piece position every shot), and what is the allowed position tolerance? Is piece rotation controlled?
8. Are frames with the piece cut off by the image border already rejected upstream (Res codes), or can they reach this dataset?

---

## 8. How to resume tomorrow

1. [ ] Measure `bave` defect sizes in px (20–30 boxes) AND piece diameter + center-offset distribution across ~50 images → confirms resolution floor (§3.1) and fixes the crop rectangle + margin (Lever 0)
2. [ ] Audit for frame-clipped pieces (content bbox touching the image border) → count, report to QA
3. [ ] Set up the environment (install anomalib; verify GPU — CPU works, slower) and run the dataset preparation script (§5)
4. [ ] Run experiment matrix configs 1–3 and 5 on `forate` first (most scraps, tagged defects)
5. [ ] Build tiling wrapper (config 4) if `bave` recall is low at configs 1–3 and 5
6. [ ] Evaluation script + heatmap contact sheet
7. [ ] Get answers to open questions §7 from QA
8. [ ] Write feasibility report: metrics table per condition × defect type × config, latency, go/no-go

*Sources: anomalib `patchcore/torch_model.py` + `lightning_model.py` (open-edge-platform/anomalib, main); PatchCore paper arXiv:2106.08265.*
