# Spec — Prep-time rule variants: OFAT grid + visual preview

Status: ready-for-agent

Derived from the grilling session of 2026-11-30 on testing image pre-processing
variants for the Area1 PatchCore POC.

## Problem Statement

As a researcher running the Area1 PatchCore study, the prep-time rule my banks see
is minimal — decode to grayscale, canonical bolt-hole rotation, registered crop,
square bilinear resize, gray replicated to 3 ImageNet-normalized channels. I have no
evidence about what the obvious pre-processing levers for industrial metal images
would do to my results, and the evidence I do have points exactly at the levers I am
not pulling:

- the study is short of go/no-go: best AUROC ≈ 0.90 (forate c6) and ≈ 0.906
  (non_forate c4g1024) against the 0.95 target, with per-family recall far below the
  0.90 target (recall_bave ≈ 0.08, ammaccatura ≈ 0.3–0.5);
- the FP/FN ROI evidence (FalsiPositiviROI / FalsiNegativiROI) shows false positives
  concentrating at hole rims and the outer-ring transition, and false negatives that
  are low-contrast relief defects (drilling bave, dents) — exactly what
  illumination correction, adaptive contrast and anti-aliased resampling target;
- the bank sees the background and the lighting drift between capture sessions as
  good-appearance variance, which eats the FPR budget (already ≈ 2.1–2.35 % against
  the 2 % cap);
- before spending a night of compute on a variant, I have no quick visual way to see
  what it actually does to real good, gray-zone and scrap images.

## Solution

One new knob of the prep-time rule: **prep_variant**, applied inside the rule's
single owner and recorded in the bank recipe. Six variants — flat-field illumination
correction, CLAHE adaptive contrast, background flatten outside the piece disc,
anti-aliased Lanczos resize, informative 3-channel input, and a full-disc polar
unwrap. The default variant reproduces today's preparation bit-for-bit.

A standalone grid script runs an OFAT (one-factor-at-a-time) screening per
condition: the condition's anchor (its night twin, re-run with its bank in cache —
rescoring-only cost) plus the six prep arms, everything else frozen. A Δ-table
against the anchor lands in the log; the researcher reads the raw values and
decides. No automatic verdict, no automatic flip.

A preview notebook applies every variant through the same seam to a fixed random
sample of good, gray-zone and scrap images per condition, showing exactly the
tensors a bank would see — the visual sanity check before the night.

Screening runs on the original seed-42 split; resplit robustness is a finalists-only
follow-up with the existing split-consistency machinery.

## User Stories

1. As a researcher, I want one prep_variant knob on the prep-time rule's single
   owner, so that every consumer prepares images the same way everywhere and a
   variant is visible in one line.
2. As a researcher, I want the default variant to reproduce today's preparation
   bit-for-bit, so that existing banks and runs stay valid and comparable.
3. As a researcher, I want a flat-field arm (high-pass illumination correction), so
   that lighting drift between trays and sessions stops entering the bank as good
   appearance.
4. As a researcher, I want a CLAHE arm (adaptive contrast equalization), so that
   low-contrast relief defects (drilling bave, dents) become visible to the
   ImageNet backbone.
5. As a researcher, I want a background-flatten arm (outside the measured piece disc
   set to the image's own background), so that the coreset stops spending patches on
   background texture at the rim transition.
6. As a researcher, I want a Lanczos arm (anti-aliased square resize), so that
   high-frequency defect structure (bave) survives downsampling without aliasing.
7. As a researcher, I want an informative-channels arm (gray, CLAHE, Sobel magnitude
   as the three channels), so that the backbone sees real edge and relief
   information instead of three identical grayscale channels.
8. As a researcher, I want a polar arm (full-disc unwrap to a 512×512 θ×r map), so
   that the ring-shaped defect geography of my pieces becomes a rectangular,
   position-aligned image.
9. As a researcher, I want the variant recorded as a bank-recipe key, so that two
   banks with the same recipe remain interchangeable and a bank can never be scored
   with mismatched prep.
10. As a researcher, I want the bank cache key to change automatically when the
    variant changes, so that a stale bank can never be reused under a new prep rule.
11. As a researcher, I want a recipe mismatch on load to name the prep_variant
    field, so that a refit instruction tells me exactly which knob drifted.
12. As a researcher, I want an unknown variant name to fail loudly before any work,
    listing the allowed values, so that a typo can never silently run as "none".
13. As a researcher, I want every grid arm to differ from its condition's anchor by
    exactly the prep_variant, so that the comparison isolates one factor at a time.
14. As a researcher, I want the anchors to be the conditions' night twins (forate
    c6 at 768/L12, non_forate c4g1024 at 1024/L23), so that the grid compares
    against the study's reference configurations.
15. As a researcher, I want the arms to run at the clean study policy
    (augmentation none, gray_split none), so that no unlanded policy flip interacts
    with the prep factor.
16. As a researcher, I want the anchor re-run in the same night as the arms with its
    bank served from cache (rescoring only), so that the whole comparison table is
    measured uniformly in one night without paying a refit.
17. As a researcher, I want the grid as one standalone script with no arguments that
    runs both conditions in order, so that the screening is one command and one
    night.
18. As a researcher, I want a Δ-table against the anchor in the log at the end of
    the night (ΔAUROC, Δrecall per defect family, ΔFPR, with absolute values for
    context), so that I can rank the variants without hand-joining 14 rows.
19. As a researcher, I want the fit knobs frozen at the twins' values (sequential
    8192×5, crop margin of night, max/1-NN scoring), so that the grid explores prep,
    not fit.
20. As a researcher, I want the variant parameters fixed as study constants written
    down in one place (this spec), so that arms differ only by variant name and no
    parameter drifts silently between runs.
21. As a researcher, I want no automatic acceptance verdict or default flip from
    this grid, so that the judgment on the values stays mine.
22. As a researcher, I want the gray-zone and scrap buckets scored as usual in every
    arm, so that I can see per-family recall movement, not just AUROC.
23. As a researcher, I want the screening on the original seed-42 split, with a
    resplit of the finalists as a later step, so that split-robustness cost is paid
    only on promoted candidates.
24. As a researcher, I want a preview notebook that imports the variants from the
    same seam as the grid, so that the preview can never drift from what the banks
    actually see.
25. As a researcher, I want the preview to sample 4 good, 4 gray-zone and 4 scrap
    images per condition at a fixed seed, so that the grid of previews shows real
    variability and stays reproducible.
26. As a researcher, I want the preview to show images after the full prep-time rule
    including the twin's input resize (polar at its native 512), so that I judge
    exactly what the model sees.
27. As a researcher, I want the preview laid out as variant rows × example columns
    per condition with the channels arm shown as a composite, so that I can compare
    variants at a glance.
28. As a researcher, I want the polar arm scored at image level only, so that the
    grid does not grow a Cartesian-to-polar region-mask port it does not need yet.
29. As a researcher, I want scoring, map aggregation, the operating-threshold rules
    and the latency rule untouched, so that arm comparisons isolate the prep as the
    only difference (prep is excluded from the latency rule by definition).
30. As an agent implementing this feature, I want the variant registry as one
    module-level table of named parameter sets beside the prep-time rule, so that
    the allowed names and their study constants are enumerable by tests.
31. As an agent implementing this feature, I want each variant as a pure, stateless
    image-to-image step composed inside the seam, so that no variant ever sees
    loaders, extractors, tiles or the dataset tree.
32. As an agent implementing this feature, I want CPU-only black-box tests with tiny
    synthetic images, so that variant behavior is pinned without the dataset tree or
    a GPU.

## Implementation Decisions

- **One widened seam, no new ones.** `prep_variant` is a parameter of the prep-time
  rule's single public function (the `load_frame` seam): decode → canonical rotation
  → registered crop → variant → square resize, with the variant slot empty for the
  default. Every variant composes inside it; no parallel pre-processing module, no
  consumer prepares images on its own. The registry of allowed names and their
  parameter constants is a module-level table in the same module.

- **Recipe schema grows by one key.** `prep_variant` ("none" | the six names) joins
  the bank recipe next to `augmentation` and `gray_split`, carried as a study-level
  `PocConfig` field, validated by the existing study-values check, flowing into the
  recipe builder → cache key → load-time field-by-field comparison. The schema
  change invalidates every cached bank exactly once (accepted precedent). The key
  defaults to "none", which reproduces the previous recipe's behavior — old runs
  stay interpretable, new banks are keyed apart.

- **Variant definitions (study constants, recorded here and nowhere else).** All
  variants operate on the prepared grayscale crop at native resolution, before the
  square resize, and are deterministic functions of the pixels:
  - *flatfield*: high-pass illumination correction — subtract a Gaussian blur of
    the crop at σ = 60 px (full-frame scale) and restore the crop's own mean, then
    clip back to the 8-bit range. Kills low-frequency shading; keeps defects.
  - *clahe*: contrast-limited adaptive histogram equalization, clip limit 2.0, tile
    grid 8×8, on the 8-bit crop. Implemented on the existing scientific stack
    (numpy/scipy/PIL) — OpenCV is rejected as a heavyweight addition; the
    scikit-image adaptive equalization is the acceptable fallback if the hand-rolled
    version proves burdensome.
  - *flatbg*: pixels outside the measured piece disc (center and diameter from the
    framing cache columns) set to the image's own background median — the
    background-median-fill convention the warps already established, never black.
    Rows without a measured bbox pass through unchanged (the crop fallback already
    owns that case); the grid's Δ-table stays readable because the fallback is
    flagged upstream by framing.
  - *lanczos*: the same square resize with Lanczos resampling instead of bilinear —
    the anti-aliased downsampling of the last prep step.
  - *channels*: the gray-replication step at the consumers' normalize-to-tensor tail
    is replaced by a real 3-channel stack — (grayscale, CLAHE, absolute Sobel
    magnitude), each at the twin's input size, each normalized with the study's
    existing ImageNet constants. The seam's return contract widens from "grayscale
    array" to "grayscale or 3-channel array" for this variant only; the replication
    tail becomes an expand-to-3-channels step that is the identity for the default
    and a stack here.
  - *polar512*: full-disc polar unwrap — 512 uniform angles × 512 uniform radii from
    the measured piece center out to the crop radius, bilinear sampling. For this
    arm the unwrap replaces the crop+resize pair entirely (the crop is the disc); the
    design's layer set and the scoring path are unchanged, scoring is image-level.
    The unwrap composes after the rotation step, which is a no-op at the twins'
    rotation=False designs.

- **Grid script.** One standalone, import-safe script (no arguments): for
    `forate` then `non_forate` — (1) the anchor: the condition's twin design (forate
    c6 = 768/L12; non_forate c4g1024 = 1024/L23) at the night PocConfig (sequential
    8192×5, crop margin of night, max/1-NN), re-run first with its bank served from
    cache (rescoring-only when the cache holds; a missing cache pays the refit —
    accepted); (2) the six arms: the twin's design renamed with a per-variant
    suffix, same PocConfig with the arm's `prep_variant`. One run at a time, VRAM
    freed after each. At the end, per condition, a Δ-table in the log: anchor and
    arms as rows, absolute AUROC / recall per defect family / FPR plus the deltas
    against the anchor. The night summary CSV carries the rows as usual. The script
    never rewrites history and never flips study defaults.

- **No automatic verdict.** Unlike the factorial blocks, this grid emits numbers
    only — acceptance judgment and any promotion of a variant into the twins'
    configuration are human decisions for a later round (combinations of the
    winners, then parameter sweeps, then a resplit of the finalists via the
    split-consistency machinery).

- **Preview notebook.** One notebook, zero duplicated pre-processing logic — it
    imports the seam and the registry. Per condition: 4 good, 4 gray-zone and 4
    scrap images sampled from the manifest at a fixed seed (42), every variant plus
    the anchor applied through the same seam at the twin's input size (polar at its
    native 512×512), displayed as a grid — variant rows × example columns, the
    channels arm rendered as a composite, the rest grayscale.

- **Scoring untouched.** No test-time preparation beyond the rule: the scoring path,
    map aggregation, operating-threshold rules and the latency rule are agnostic to
    everything in this spec. Prep is excluded from the latency rule by definition;
    the polar unwrap costs prep time only.

## Testing Decisions

- **What makes a good test here.** Black-box through the public seams only — the
  prep-time rule's function with a variant argument, the registry of names, the
  recipe builder → cache key → load path, and the fit/score seam — asserting on
  externally observable behavior: returned arrays, raised errors, recipe fields,
  cache paths, bank meta. Never inspecting variant internals. CPU-only, tiny
  synthetic images and rows, no dataset tree, no GPU.

- **Variant behavior through the seam.** Prior art: the preprocessing tests. Cases:
  unknown variant name rejected loudly listing the allowed values; the default
  variant is bit-identical to the no-variant call (the identity guarantee every
  other test leans on); flatfield flattens a synthetic smooth gradient to near-
  constant while keeping shape/dtype; clahe keeps shape/dtype and expands local
  contrast; flatbg sets outside-disc pixels to the background median on a synthetic
  disc and never to black; lanczos differs from bilinear on a synthetic high-
  frequency pattern and keeps shape; channels returns the 3-channel contract with
  channel 1 equal to the grayscale input; polar returns a 512×512 array whose
  sampling is radius→row ordered from the center. Synthetic PNGs in temp dirs.

- **Recipe seam.** Prior art: the bank-recipe and bank-cache-path tests. Cases:
  `prep_variant` round-trips in the recipe; a load with a drifted variant names the
  field; two variants of the same inputs produce different cache keys; the default
  key coexists with pre-spec banks' behavior (new banks keyed apart, none-behavior
  identical).

- **Fit/score seam.** Prior art: the dataset-prep and scoring-seam tests. With a
  fake extractor and synthetic rows: a variant fit produces a bank distinct from the
  none fit; the none-variant fit is bit-identical to the current fit (the identity
  invariant, end to end); an augmented-policy × variant combination composes in the
  documented order (views are drawn on the variant-prepared originals).

- **Not unit tests.** The grid itself, the Δ-table and the preview notebook are
  experiment runs on real data — the study's own artifacts — not unit tests; the
  dataset tree is not available in test environments.

## Out of Scope

- Combinations of variants (round 2), hyperparameter sweeps of any variant's
  constants (round 3), and augmentation × prep interaction arms — the grid is OFAT
  at clean policy by decision.
- Any automatic acceptance verdict, default flip or promotion path from this grid.
- Region/pixel analysis for the polar arm: the anelli masks stay Cartesian; a polar
  region-mask port is a separate decision.
- The merged pseudo-condition: the grid is per-condition only.
- Any change to framing measurements, the framing pipeline version, the scoring
  path, map aggregation, the operating-threshold rules or the latency rule.
- Resplit robustness of the arms (finalists only, later, via the existing
  split-consistency machinery).
- GLOSSARY changes: the prep-time rule definition already covers a variant knob;
  "prep_variant" is an implementation name, not a new domain term.

## Further Notes

- **Anchor re-run departs from the reuse precedent on purpose.** The
  bank-augmentation spec reused its twins as controls and never re-ran them; here
  the grilling decision is to re-run the anchor with the bank in cache — rescoring
  costs minutes, the whole table lands in one summary CSV, and the "historical
  numbers vs tonight" risk disappears. The comparability argument (identical
  recipe, identical seed-42 split baked into the dataset tree) is verified as of
  this session: no study flip has ever landed, the framing pipeline version is
  unchanged.
- **Current reference numbers** (the 2026-11-26/27 per-condition nights, sequential
  8192×5, max/1-NN): forate c6 AUROC 0.897, non_forate c4g1024 AUROC 0.906; FPR at
  the 5 % operating threshold ≈ 2.35 % / 2.21 %.
- **Polar and the twins' geometry.** The twins are rotation=False designs, so the
  polar arm composes over a no-op rotation; a future polar arm on rotated designs
  would unwrap the canonically-rotated disc — the documented composition order
  already covers it.
- **The channels arm widens a contract.** The seam's grayscale-array return type
  gains a 3-channel case; every consumer's replication tail must tolerate both.
  This is the one place a variant reaches past pure pixel-to-pixel mapping, and the
  tests pin it explicitly.
- **Budget.** 14 runs (7 per condition × 2), the anchors served from cache when
  present — comfortably one night at the observed per-run times of the recent
  merged sweeps.
- **Rollout is one step**: the knob is inert by default ("none"), the grid is a
  standalone script, and no consumer changes behavior until a variant is promoted
  by a human decision.
