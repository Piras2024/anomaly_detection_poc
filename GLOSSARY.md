# Area1 PatchCore POC

Defect-detection study on Area1 industrial images (forate / non_forate): a PatchCore
memory bank is fit on good images and scores validation-good, scrap and gray-zone images
against a go/no-go FPR target.

## Language

**Bank recipe**:
The complete identity of a memory bank: the prep-time rule its training data was prepared
under, plus its fit parameters. Two banks with the same recipe are interchangeable.
_Avoid_: bank metadata, bank config, expected_meta

**Prep-time rule**:
The deterministic preparation every image undergoes before entering a bank or being
scored: decode, canonical rotation, crop, resize and normalization. Excluded from the
latency rule by definition.
_Avoid_: preprocessing, data pipeline, framing

## Regions

**anello_esterno**:
The geometric ring 0.90–1.06 × the piece radius about the piece center, where rim defects
(bave di bordo, ammaccature di bordo) live.
_Avoid_: ring, rim, border, anello

**anello_interno**:
The geometric ring 0.25–0.34 × the piece radius about the piece center ([1.00, 1.36] × the
central-hole edge at ≈ 0.25 r), the crown of surface around the hole where drilling bave appear;
content-free geometry so a defect cannot drag its own mask.
_Avoid_: hole rim, bordino, inner ring

**anelli**:
The composed scoring variant `anello_esterno | anello_interno`, the study's headline mask,
defined once in `pixel_baseline.region_variant_mask`.
_Avoid_: rings, region set

**Satellite holes**:
_Retired_ 2026-11-27: the exclusion retired — the rings are geometric and the satellites
live outside them — see `.scratch/anelli-regions-night-config/spec.md`.

**Retired**:
**Faccia** and **Bordino**, retired 2026-11-27 — the region set is anello_esterno /
anello_interno / anelli; see `.scratch/anelli-regions-night-config/spec.md`.

## Decision

**Anchor run**:
A condition's top run judged on the anchor seed's original split — the night's
leader — carried into the split-consistency table as anchor rows: every number
recomputed at the 5% Operating threshold from its historical scores.csv.
_Avoid_: baseline run, twin, historical row

**Anchor seed**:
Seed 42: the dataset preparation's original greedy-20% draw, the fixed reference
every resplit draw must stay distinct from — and the sanity check's target: the
greedy at 42 on prep-ordered rows must reproduce the on-disk good split.
_Avoid_: base seed, original seed

**Collision advance**:
The distinct-draws tie-break: a resplit draw whose val-tray assignment repeats an
earlier draw's (or the anchor seed's) has its seed advanced by 1 and recomputes
until every assignment is pairwise distinct — deterministic and documented.
_Avoid_: reseed, retry, bump

**Draw**:
One seeded resplit of a condition's good train/val split: a re-draw of the same
greedy-20% protocol at a different seed, never a new split design.
_Avoid_: shuffle, attempt, iteration

**Image draw**:
The per-image split design of the twin masked-fit forate notebook: one seeded draw at
`SPLIT_SEED = 42` — a knob distinct from the global `runner.set_seed` — reassigns a
condition's good in-POC train/val split image by image (i.i.d., no tray constraint:
same-tray images may straddle train and val — the tray-correlation effect is exactly
what the twin measures). Sizes stay pinned to the on-disk split via the derived val_frac,
the seam is the pure `resplit_good_per_image` in `intake.py`, and the audit CSV
`.kilo/skill/fp-pass/split_assignments_image_seed42.csv` (kept next to the fp-pass skill,
moved out of `poc_output/`) sits deliberately outside the
`split_assignments_seed*.csv` glob `experiments_archive/split_consistency.ipynb` audits — a new split design
on its own terms. See `.scratch/patchcore-image-split/spec.md`.
_Avoid_: per-image resplit, image resplit, shuffled split

**Operating threshold**:
The score above which an image is rejected, set on validation-good images by the quantile
rule (default) or the rank rule (the study's official rule).
_Avoid_: cutoff, soglia

**Go/no-go**:
The study's acceptance verdict on a run: AUROC at least 0.95, recall at least 0.90 per
defect family, FPR at most 2 % on validation-good.
_Avoid_: gate, pass/fail

**Manifest**:
The per-image table of record: provenance, condition, label, split, QA flags and the
framing measurements. Written once by dataset preparation, augmented in memory by framing;
everything downstream reads it.
_Avoid_: dataset index, CSV, metadata table

**Gray-zone**:
The borderline bucket — images tagged as doubtful or acceptable — scored and reported but
excluded from training-good and from headline metrics.
_Avoid_: borderline set, gray bucket

**Resplit**:
The split-consistency study's redraw of one condition's good in-POC train/val split:
whole trays reshuffled between train and validation-good by the original greedy-20%
protocol, the seed the only difference — scrap stays in test, gray and exclusions pass
through untouched; below 50 val-good the 5% Operating threshold quantile degenerates,
so a thin draw fails loudly. See `.scratch/split-consistency/spec.md`.
_Avoid_: re-split, resampling, reseeding
