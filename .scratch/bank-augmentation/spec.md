# Spec — Bank augmentation (fit-time views) + gray-zone split experiment

Status: ready-for-agent

Derived from the grilling session of 2026-11-27 on adding data augmentation to the
Area1 PatchCore POC, removing the FPS coreset mode, and running a gray-zone
training-split experiment.

## Problem Statement

As a researcher running the Area1 PatchCore study, I fit every memory bank on the
training-good images exactly as they were captured. The canonical-rotation alignment
is off in every headline run (and impossible for non_forate, which has no reference
holes), so the bank only covers whatever orientations the training goods happened to
be in; likewise their photometric appearance is whatever the capture session's
lighting produced. Good appearance variability is under-covered, and a scoring patch
that resembles any under-covered good appearance scores low — the opposite of what
the bank is for. This shows up in the results three ways:

- the good anomaly-score distribution has a long tail (the score_train view): some
  good images score high against the bank, which drags the operating threshold up
  and eats the FPR budget (currently 2.35 % / 2.21 %, already above the 2 % cap);
- the study is short of go/no-go: best AUROC ≈ 0.90 (forate c6) and ≈ 0.906
  (non_forate c4g1024) against the 0.95 target, with per-family recall far below the
  0.90 target;
- I have no evidence about whether the gray-zone bucket would help the bank: the
  acceptable half of it is exactly the kind of good-coverage the bank may be missing,
  but training on it uncontrolled risks planting defect patches (the bucket contains
  three ammaccatura rows — a named defect family) and silently collapsing recall.

Meanwhile the FPS coreset mode has proven worse than sequential on every comparison
and is dead weight the codebase keeps maintaining.

## Solution

Add fit-time augmentation as a bank-recipe-selected policy, running only in the
sequential fit: epoch 1 streams the clean prepared originals, and every later epoch
streams one fresh random view per image — full-range rotation plus a random flip
(the **geo** arm), optionally plus bounded photometric jitter (the **geo+photo**
arm). Out-of-frame areas fill with the image's own background median. Draws are
derived deterministically from the recipe's seed, so refits stay bit-identical.
Scoring, the operating threshold and the latency rule are untouched.

Delete the FPS coreset mode outright — its branch, its recipe keys, its night arms
and its benchmark — so the fit path is sequential-only.

Run one experiment matrix per condition: {training-set: baseline | gray-zone
tag-split} × {augmentation: none | geo | geo+photo}, against the existing
un-augmented twins as controls. The gray-zone arm splits the borderline bucket by
its filename verdicts — acceptable tags join training-good, doubtful/sporco/untagged
hold out and are scored as a contamination diagnostic only, and the ammaccatura rows
go to neither side and are flagged as a data-QA finding. Acceptance per arm is
go/no-go non-inferiority plus a demonstrated reduction of the good-score tail; a
passing arm becomes that condition's default recipe.

## User Stories

1. As a researcher, I want fit-time augmentation selected by a bank-recipe policy, so
   that a bank's identity includes exactly the views its training data was seen
   through.
2. As a researcher, I want a geometric-only arm (full-range rotation + random flips),
   so that I can measure how much of the gain is orientation coverage.
3. As a researcher, I want a combined arm (geometric + bounded photometric jitter),
   so that I can measure what appearance drift adds on top of orientation coverage.
4. As a researcher, I want epoch 1 to stream the clean un-augmented originals, so
   that an augmented bank is guaranteed a superset of today's coverage and an
   augmented fit can never be worse purely because of augmentation artifacts.
5. As a researcher, I want fresh random views per image per epoch, so that five
   epochs yield five diverse views per image at zero extra forward passes.
6. As a researcher, I want rotation drawn over the full 0–360° circle, so that the
   bank covers the orientation circle the scoring images actually arrive at now that
   no canonical alignment exists.
7. As a researcher, I want out-of-frame areas filled with the image's own background
   median, so that a rotated view never introduces black borders the bank would learn
   as good appearance.
8. As a researcher, I want augmentation draws derived deterministically from a recipe
   seed per (image, epoch), so that two fits from the same inputs produce
   bit-identical banks and a refit is reproducible from the manifest and recipe
   alone.
9. As a researcher, I want the augmentation policy and its seed stored as bank-recipe
   keys, so that two banks with the same recipe remain interchangeable and an
   augmented bank can never be silently loaded where a clean bank was expected.
10. As a researcher, I want the recipe completeness check to keep working with the
    grown schema (inapplicable keys as explicit nulls), so that one schema covers
    augmented and clean banks.
11. As a researcher, I want the bank cache key to change automatically when the
    recipe schema changes, so that all cached banks refit exactly once without
    manual cleanup.
12. As a researcher, I want a recipe mismatch on load to name the new fields, so
    that a refit instruction tells me exactly which knob drifted.
13. As a researcher, I want the photometric ranges fixed as study constants written
    down in one place (this spec), so that the arms differ only by policy name and
    no range drifts silently between runs.
14. As a researcher, I want scoring, operating-threshold setting, map aggregation
    and the latency rule completely untouched, so that arm comparisons isolate the
    bank content as the only difference.
15. As a researcher, I want the FPS coreset mode deleted — branch, recipe keys,
    night arms, benchmark script — so that no dead path is maintained or silently
    compared against again.
16. As a researcher, I want an experiment whose recipe still asks for FPS to fail
    loudly naming the retired key, so that no silent fallback masquerades as a
    result.
17. As a researcher revisiting old runs, I want the runs_archive recipes untouched,
    so that historical evidence stays exactly as recorded.
18. As a researcher, I want a gray-zone arm that splits the borderline bucket by its
    filename verdicts — buono/buona/accettabile into training, dubbio/dubbia/sporco
    and untagged held out — so that the safest images enrich the bank while the
    doubtful ones stay out.
19. As a researcher, I want the ammaccatura rows inside the gray bucket excluded
    from both sides and flagged, so that a tagged defect family can never be trained
    as good.
20. As a researcher, I want the gray split recorded as a recipe key, so that a
    gray-split bank is never confused with a baseline bank.
21. As a researcher, I want the held-out gray-zone scored in the same run against
    the fitted bank, so that I get the contamination answer without a manual pass.
22. As a researcher, I want the held-out gray-zone verdict to stay diagnostic only —
    excluded from go/no-go and headline metrics — so that a contamination signal
    can never masquerade as an acceptance result.
23. As a researcher, I want the contamination signal readable at a glance: held-out
    gray-zone scores rising versus the baseline bank means the bank learned
    gray-zone appearance it should not have, so that I can act on it without
    re-deriving the logic.
24. As a researcher, I want the full {baseline | gray-split} × {none | geo |
    geo+photo} factorial run on both conditions, so that I can see whether
    gray-zone training substitutes for or stacks with augmentation.
25. As a researcher, I want every arm compared against its same-training-set
    un-augmented control at identical fit knobs (coreset size 8192, epochs 5, no
    sweep), so that the comparison isolates one factor at a time.
26. As a researcher, I want train-good and validation-good tail metrics (p95/p99/max
    score) emitted into the run summary for every run, so that the long-tail
    hypothesis is judged on numbers, not notebook eyeballing.
27. As a researcher, I want train-good scored against each fitted bank through the
    existing scoring seam, so that the tail of the very images the bank was fit on
    is measured per run.
28. As a researcher, I want acceptance per condition to require go/no-go
    non-inferiority AND a lower good-score tail, so that an arm wins on evidence
    or not at all.
29. As a researcher, I want a passing arm to become that condition's default recipe
    automatically in the study configuration, so that accepted improvements land
    without a separate migration.
30. As a researcher, I want the augmentation and split knobs as study-level
    constants next to the existing coreset constants, so that running the factorial
    is passing modified study configurations, not rewriting experiment designs.
31. As an agent implementing this feature, I want the augmentation exposed as one
    pure seam beside the prep-time rule — prepared grayscale array in, augmented
    grayscale array out — so that it never sees loaders, extractors, tiles or the
    dataset tree.
32. As an agent implementing this feature, I want the gray split as one pure
    row-selection function at the runner's training-row assembly, so that eligibility
    logic stays testable without the dataset tree.
33. As an agent implementing this feature, I want CPU-only black-box tests with tiny
    synthetic arrays and manifests, so that the suite runs anywhere without a GPU.
34. As a researcher revisiting this POC later, I want the recipe schema change to be
    the single invalidation event for both the FPS retirement and the new keys, so
    that banks refit once, not twice.

## Implementation Decisions

- **FPS mode deleted outright.** The fps branch in the memory-bank fit, the
  `coreset_mode` recipe key and the FPS-only keys (pool ratio, pool seed, pool caps,
  VRAM fraction), the fps arms in the night-run matrix, the sequential-benefit
  benchmark script and the mode-dispatch tests are removed. The fit path becomes
  sequential-only; the distance-matrix capacity bound (|M|² fp32, 268 MB at 8192)
  is already the accepted operating point. Historical archives are never rewritten.

- **Recipe schema.** The key set shrinks by the FPS-only keys and grows by three:
  `augmentation` ("none" | "geo" | "geo_photo"), `aug_seed` (integer; draws derive
  from it per (image, epoch)), `gray_split` ("none" | "tag"). Every key always
  present, inapplicable as explicit null — the completeness check and field-by-field
  comparison keep working unchanged. The schema change invalidates every cached bank
  exactly once (accepted precedent).

- **One new seam: the view function.** A pure module-level function beside the
  prep-time rule's owner: `(prepared grayscale array, policy, derived seed) →
  augmented grayscale array`. It composes *after* the full prep-time rule (decode,
  crop, resize; rotation off), never sees loaders, extractors, tiles or the dataset
  tree, and has no state.

- **View policy (geo).** Rotation drawn uniform over 0–360°; flip drawn uniform over
  {none, horizontal, vertical}; fill with the image's own background median — the
  convention the framing warp already established (never black). Applied to the
  prepared square array.

- **View policy (geo_photo).** Same geometric draws plus, per view: brightness ±10 %,
  contrast ±10 %, gamma uniform in [0.8, 1.25], Gaussian noise σ ≤ 2 % of the 8-bit
  range, blur σ ≤ 1 px. These ranges are study constants recorded here and nowhere
  else; the recipe carries the policy name, not the ranges.

- **Epoch stream.** Epoch 1 streams the clean prepared originals; epochs 2+ stream
  one fresh view per image per epoch, in manifest order. The stream feeds the
  existing sequential builder seam unchanged. Forward count per fit is unchanged:
  same epochs, same stream size. A `geo`/`geo_photo` fit with epochs = 1 is
  bit-identical to an `augmentation = "none"` fit (epoch 1 is clean) — the black-box
  invariant the tests assert.

- **Gray-zone tag split.** One pure function at the runner's training-row assembly:
  borderline rows are classified by their filename verdict suffixes —
  buono/buona/accettabile join training-good; dubbio/dubbia/sporco and rows without
  a verdict join the holdout; ammaccatura rows join neither and are reported as a
  data-QA finding (count and identities in the run log/summary). The split is
  deterministic from the manifest — no seed, no randomness. The policy is recorded
  as the `gray_split` recipe key. The holdout is scored in-run against the fitted
  bank through the existing scoring seam and reported as its own summary section;
  it never enters go/no-go or headline metrics.

- **Tail metrics.** Every run's summary gains train-good and validation-good
  p95/p99/max score columns. Train-good rows are scored post-fit through the
  existing scoring seam (one extra scoring pass over the train set per run —
  accepted cost); validation-good scores already exist as a by-product of threshold
  setting.

- **Study configuration.** `augmentation`, `aug_seed` and `gray_split` live as
  study-level constants next to the existing coreset constants; experiment-design
  entries stay prep-only and untouched. The factorial is run by passing modified
  study configurations into the night runner.

- **Experiment matrix.** Per condition: {training-set: baseline | gray-split} ×
  {augmentation: none | geo | geo+photo} = 6 cells. The baseline-none cell reuses
  the existing night twins (forate c6 sequential 8192×5, AUROC 0.8992;
  non_forate c4g1024 sequential 8192×5, AUROC 0.9058) — same knobs, validated
  artifacts. 5 new runs per condition, 10 total. Coreset size (8192) and epochs (5)
  are frozen across all cells; any size/epoch sweep is a later decision.

- **Acceptance and default flip.** Per arm vs its same-training-set control:
  go/no-go non-inferiority (AUROC ≥ 0.95, recall ≥ 90 % per defect family, FPR ≤ 2 %
  on validation-good) AND a lower good-score tail (p99 and max, on train-good and
  validation-good). Judged per condition; a passing arm becomes that condition's
  default in the study configuration. Failing arms change nothing.

- **Scoring untouched.** No test-time augmentation: the scoring path, map
  aggregation, latency/warmup rule and operating-threshold rules are agnostic to
  everything in this spec — the bank is still a tensor the k-NN path chunks against.

## Testing Decisions

- **What makes a good test here.** Black-box through the public seams only — the
  recipe builder, recipe → fit → save → load → score, the view seam (pure arrays),
  and the gray-split function (pure row selection) — asserting on externally
  observable behavior: recipe round-trip, mismatch errors naming the new fields,
  bank meta, score vectors, summary columns, raised errors. Never inspecting
  internals. CPU-only, tiny synthetic arrays and manifest rows, fake extractors, no
  dataset tree, no GPU.

- **View seam.** Property and example tests on small arrays: rotation+flip keep
  shape and dtype; fill value equals the image's background median, never 0;
  identical inputs and derived seed give identical outputs; the epoch-1 invariant
  (augmented fit at epochs=1 ≡ clean fit) holds end-to-end through the fit seam.
  Prior art: the preprocessing tests.

- **Recipe seam.** New keys round-trip; the retired FPS keys are rejected by name on
  load; inapplicable keys are explicit nulls; completeness check fails loudly
  listing missing keys. Prior art: the bank-recipe tests.

- **Gray split.** Synthetic borderline rows covering every verdict class, the
  untagged case and the ammaccatura exclusion; expected (train, holdout, excluded)
  partition asserted as data. Prior art: the intake/val-scrap tests.

- **Fit/score seam.** With a fake extractor and synthetic loader: an augmented
  sequential fit yields a bank ≤ coreset size, bit-identical across refits from the
  same inputs and recipe; a different `aug_seed` changes the bank (the seed is
  load-bearing); loading with a drifted augmentation or gray_split key names the
  field. Prior art: the sequential-coreset and scoring-seam tests.

- **Not unit tests.** The factorial, the tail comparison and the acceptance verdict
  are experiment-matrix runs on real data — the study's own artifacts, metrics per
  run — not unit tests; the dataset tree is not available in test environments.

## Out of Scope

- Test-time augmentation and any change to scoring, map aggregation, the
  latency/warmup rule or the operating-threshold rules.
- Augmentation operators beyond the listed geometric and photometric set (no cutout,
  no elastic, no noise-injection families).
- Random gray-zone split policies, per-tag weighting, or a gray-zone fraction knob —
  the tag policy is deterministic; a seeded random policy would grow the schema
  later if ever wanted.
- Coreset size / epoch sweeps; the knobs are frozen at the twins' 8192×5.
- Tiled fits: the augmentation path is the global fit loop only; an augmented tiled
  experiment fails loudly (not-implemented), mirroring the sequential step-1
  precedent.
- Training-set eligibility changes beyond the gray-split arm (QA-flag filtering,
  condition merging, dedup).
- Any GLOSSARY change: augmentation is already covered by the Bank recipe definition
  ("its fit parameters"); the gray-zone entry describes the study default, which the
  experiment arm deliberately overrides without redefining the term.

## Further Notes

- **Matrix arithmetic correction.** The grilling session's round-5 message said
  "8 new runs"; the factorial is 6 cells per condition and with the baseline-none
  cell reused from the existing twins it is 5 new runs per condition — **10 new
  runs**, 12 cells counted with the reused controls.
- **Data-QA finding to surface, not bury.** Three ammaccatura rows (a named defect
  family) sit inside the borderline/good bucket, one flagged as tagged-in-good.
  Their exclusion from the gray-split experiment is in scope; what to do with them
  long-term (relabel, move, qa_exclude) is not — surface them in the run output so
  the finding is actionable.
- **Gray-split arms shrink as well as grow the train set.** Acceptable-tag rows add
  ~3 images to forate and ~14 to non_forate; the holdout removes them from scoring
  pools they were never in (gray-zone is scored and reported, excluded from
  training-good) — the only pool change is the training side.
- **Tail metrics change the summary schema.** Downstream consumers of the night
  summary CSV (report, plots) must tolerate the new columns; nothing reads them
  positionally today.
- **Rollout is one step** (global fit path only), unlike the sequential mode's
  two-step rollout — every headline config is already global, so there is no step 2
  to stage.
- **Twins are reused, not re-run.** The baseline-none controls are the existing
  night runs at identical knobs; if the study configuration changes for any other
  reason before this lands, the twins must be re-run in the same matrix instead.
