> [2026-11-27] Superseded by .scratch/anelli-regions-night-config/spec.md: the region set is now anello_esterno/anello_interno/anelli (faccia and bordino retired), and the regional notebook rescores the night's c6 / c4g1696 banks.

# Spec — The pixel baseline owns its geometry (pixel_baseline module)

Data: 2026-11-26 · Provenienza: architecture review 2026-11-26 (candidate 4) + grilling (Q1–Q9, tutte confermate)
Status: ready-for-agent

---

## Problem Statement

The study's second detector — the pixel baseline (median template of training-good,
`|image − median|`, smoothed, aggregated under region masks) — is the one method that
sees the bave signal PatchCore misses, and its region geometry (faccia, anello, bordino,
satellite exclusion) is what the approved regional study is built on. None of this lives
in a module: it exists only as notebook cells, and the copies have already drifted. Two
adjacent cells define two different bordino rules under the *same function names*, so
running cells out of order silently swaps which result gets printed; the two notebooks'
median templates were computed on different training samples (one forgets the
frame-clipped exclusion); constants like the fallback radius are frozen in five places
each. "The baseline" is three silent variants in one repo.

The approved regional spec pinned its implementation as "new notebook, no changes to
existing flat modules" — the very rule that forces a fourth in-notebook mask generation
and an import *from a notebook*, which Python cannot do. This spec reopens that decision
narrowly: the geometry gets an owner before the regional phase copies it again.

## Solution

One module, `pixel_baseline`, owns the pixel-level baseline method and its region
geometry: per-image region masks built from the framing measurements, projection of those
masks onto the model's map grid, and the median-template diff scorer. The drifted
generations are replaced by one canonical version each (decisions below), the notebooks
become thin callers, and the regional notebook imports the geometry instead of
re-deriving it. Pure geometry becomes testable with synthetic pieces — no GPU, no
dataset, no real images.

## User Stories

1. As a researcher, I want one canonical bordino rule, so that "BORDI" numbers always mean the same geometry regardless of which notebook produced them.
2. As a researcher, I want the median template to exclude frame-clipped images, so that the baseline's training reference follows the same rule as the memory bank's.
3. As a researcher, I want the baseline to support canonical rotation, so that rotated and unrotated comparisons use the same code path.
4. As a notebook author, I want region masks as one function call per image, so that my cells contain analysis, not numpy geometry.
5. As a notebook author, I want the ring fractions, hole gray threshold, dilation and fallback radius as named parameters, so that I stop hardcoding magic numbers per cell.
6. As a notebook author, I want to import the baseline's scoring from a module, so that the regional comparison row doesn't depend on an unimportable notebook.
7. As a researcher running the regional study, I want faccia/anello/bordino masks projected onto the map grid with the approved bleed rule, so that masked PatchCore aggregation uses the same geometry as the baseline.
8. As a researcher, I want the satellite exclusion with the approved margin, so that the four rotating holes stop polluting every region's score.
9. As a maintainer, I want the fallback radius as one explicit parameter, so that a dataset change can never silently move mask geometry.
10. As a maintainer, I want the fallback radius NOT derived from the cache at runtime, so that mask behavior is frozen and explicit rather than data-dependent.
11. As a maintainer, I want three drifted generations deleted, so that no notebook can resurrect a retired variant.
12. As an experimenter, I want geometry tests on synthetic pieces, so that ring bounds, exclusion disks and dilation are checked by assertions instead of eyeballed overlays.
13. As an experimenter, I want the non-integer map-grid projection tested, so that the 1696→448 scaling pitfall stays fixed.
14. As an experimenter, I want the ≥2σ bleed tested, so that masked aggregation never leaks hole-edge values through the smoothed map.
15. As a QA reviewer, I want the canonical variants recorded in the spec, so that historical numbers printed by older notebook runs are interpretable as pre-canonicalization.
16. As an agent implementing the regional study, I want the masks behind a stable interface, so that spec §4 becomes a call instead of forty lines of projection code.

## Implementation Decisions

- **Recorded decision reopened and narrowed.** The regional spec's "new notebook, no
  changes to existing flat modules" is superseded for this geometry only: the module is
  created because the regional phase provably reuses it (its §4 masks, its §5 bordi
  comparison row). Everything else in that spec's implementation stance stands.
- **New module, three public functions:**
  - `region_masks(row, …)`: per-image native-resolution masks — faccia (inner disc),
    anello (ring between the inner and outer radius fractions), bordino, satellite
    exclusion disks (detected holes plus margin) — built from the framing measurements
    (piece bbox columns, hole centroids) on the prep-time-rule frame;
  - `project_masks(…, input_size, sigma)`: projection onto the map grid with scaled
    parameters, nearest sampling for the bordino mask, and bleed dilation of at least
    twice sigma so smoothed hole-edge values stay excluded;
  - `med_diff_score(img, med, mask, sigma)`: absolute difference from the median template,
    smoothed, aggregated under a mask.
- **Canonical median template:** per-pixel median over a seeded sample of 32 training-good
  images, excluding frame-clipped images, with a separate template per rotation state when
  rotation is on. The variant without the exclusion is retired as the buggy one.
- **Canonical bordino:** the dark component containing the crop center (fallback: the
  component nearest the center), dilated by the hole-dilation knob, unclamped by the ring.
  The dilate-all-components variant is retired.
- **Rotation supported end-to-end:** masks and templates derive from the canonical-rotation
  frame through the existing aligned loader, per the prep-time rule.
- **Constants owned once as named parameters:** ring fractions, hole gray threshold, hole
  dilation, fallback radius. The fallback radius is an explicit parameter (the recorded
  ~730 value), deliberately not derived from the framing cache at runtime, so mask geometry
  cannot drift when the dataset changes.
- **Neighbouring modules unchanged in name and content:** the framing module keeps
  measurement (bboxes, hole centroids); the tiling module keeps tile geometry. The new
  module imports from them; nothing imports the new module except notebooks and tests.

## Testing Decisions

- **A good test asserts external behavior only, through the module's interface:** a
  synthetic piece (bright disc + dark satellite holes at the expected radius, on a
  background) in, masks/scores out. Pure geometry — no GPU, no dataset, no real images.
- **Cases:** ring bounds honored; satellite exclusion disks cover the holes plus margin;
  bordino is the dilated central component (fallback picks the nearest component when the
  center misses); projection onto a non-integer ratio grid (the 1696→448 case) lands where
  geometry says; bleed dilation is at least twice sigma; NaN bbox falls back to the
  recorded radius; the scorer's masked max and the three region variants; template
  construction excludes frame-clipped rows.
- **Prior art:** the bank-recipe and scoring-seam suites establish the pattern (pytest,
  CPU, synthetic inputs, one seam per test).

## Out of Scope

- Computing any new experimental results: the module reproduces the canonical variants
  defined above; it does not tune thresholds, margins or fractions.
- The regional notebook itself (its approved spec stands; it will consume this module).
- The image-prep module, scoring seam, threshold/decision and manifest-intake deepenings
  (separate candidates from the same architecture review; the scoring seam has its own
  published spec).
- Migration of historical run artifacts or re-scoring of past experiments.
- Mask caching or persistence: masks are recomputed per image by design (their position is
  per-piece), per the regional spec's own rule.

## Further Notes

- GLOSSARY.md gains the four study terms this module speaks: faccia, anello, bordino,
  satellite holes.
- The regional spec's §4 should be read, after this lands, as "use the pixel_baseline
  masks and projection" rather than as in-notebook geometry; its §5 bordi comparison row
  imports `med_diff_score` from the module instead of from a notebook.
- Sequencing: this module lands before the regional notebook is implemented.
