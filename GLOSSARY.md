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

**Faccia**:
The inner disc of the measured piece, inside the ring's inner radius — the flat face where
surface defects appear.
_Avoid_: face, center, disc

**Anello**:
The ring of the piece between the inner and outer radius fractions, where rim defects
(bave di bordo, ammaccature di bordo) live.
_Avoid_: ring, rim, border

**Bordino**:
The dark component of the central bolt hole, dilated by the hole-dilation margin — the
region where drilling bave live.
_Avoid_: central hole, hole rim, bordo

**Satellite holes**:
The four identical rotating bolt holes around the piece, excluded from every region's
score because they are positioning noise, not defects.
_Avoid_: fori satelliti, satellite holes' noise

## Decision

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
