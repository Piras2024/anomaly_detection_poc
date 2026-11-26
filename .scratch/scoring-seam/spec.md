# Spec — The scoring seam: score rows, get records with maps

Data: 2026-11-26 · Provenienza: architecture review 2026-11-26 (candidate 3) + grilling (Q1–Q7, tutte confermate)
Status: ready-for-agent

---

## Problem Statement

Scoring images against a memory bank — backbone forward, k-NN distance to the bank, map
upsampling, smoothing, aggregation — exists only buried inside the experiment runner's
orchestrator (global mode) and inside a tiled per-image function (tiling mode). The
runner's interface is all-or-nothing: manifest in, artifacts and metrics out. Any consumer
that needs the raw anomaly map — today nobody, tomorrow the approved regional-study
notebook — must copy the loop; the regional spec literally mandates reproducing the
runner's scoring lines "keeping the map". The two copies that already exist disagree on
the warmup rule (first image vs first batch), papered over by a docstring "or". Testing
scoring today means running a whole experiment against the real dataset on a GPU.

## Solution

A scoring module with one small interface: `score_rows(rows, root, extractor, bank, cfg,
poc) → records`. One bucket of manifest rows in; out come per-image records carrying the
row, the image score, the full anomaly map and the latency. Global and tiled modes are two
internal paths behind the same function; the anomaly map is always returned and the caller
decides keep or discard. The runner shrinks to orchestration — split rows, fit or load the
bank (per the bank-recipe spec), call the seam per bucket, write artifacts. The regional
notebook calls the seam directly instead of copying the loop, and scoring becomes testable
on CPU with synthetic tensors.

## User Stories

1. As a notebook author, I want to score a bucket of manifest rows through one function call, so that I don't copy the runner's scoring loop into my notebook.
2. As a notebook author, I want the anomaly map in every record, so that masked and per-region aggregations work without re-implementing the pipeline.
3. As a researcher, I want the regional stage-A scoring to reuse the exact runner path, so that masked_max comparisons against c5r measure aggregation, not pipeline drift.
4. As a researcher, I want global and tiled scoring behind one interface, so that switching a design entry between modes doesn't change my calling code.
5. As a maintainer, I want one warmup rule for latency, so that global and tiled medians are comparable and the "first image (or batch)" ambiguity is gone.
6. As a maintainer, I want the latency scope (forward + k-NN + map aggregation, prep excluded) owned in the scoring module, so that it stops living in three docstrings.
7. As a maintainer, I want the runner to read as split → bank → score → write, so that orchestration changes stop touching scoring code.
8. As a maintainer, I want tiled per-image scoring to be an internal detail, so that consumers can't grow dependencies on a second scoring surface.
9. As an experimenter, I want scoring tests on CPU with a fake extractor and a tiny bank, so that scoring regressions are caught without GPU or dataset.
10. As an experimenter, I want a test asserting the warmup record's latency is NaN in both modes, so that the unified rule stays unified.
11. As an experimenter, I want a test asserting the tiled canvas aggregates per-tile maxima and the image score is the mean of top-k tile scores, so that the aggregation contract is pinned.
12. As an experimenter, I want a test asserting the global map's smoothing honors sigma, so that map post-processing drift is caught at the seam.
13. As an agent implementing the regional study, I want the seam to return maps of known shape, so that the map-grid mask projection lands against a stable contract.
14. As a QA reviewer, I want the runner's artifacts unchanged in schema, so that existing summaries and verification scripts keep working.

## Implementation Decisions

- **One new module owns scoring**, with one public function: `score_rows(rows, root,
  extractor, bank, cfg, poc)`. `rows` is one bucket's manifest rows; `cfg` is the design
  entry as it exists (tiling flag, tile size/stride or input size, rotation, crop); `poc`
  supplies tile top-k, tile pad and score sigma. Six parameters, no presets.
- **Dispatch on the cfg's tiling flag**: global path (dataset → loader → forward → k-NN →
  upsample → smooth → max) and tiled path (tiles → batches → forward → k-NN → upsample →
  smooth → canvas max → top-k) become internal. The tile geometry helpers (positions,
  keep-filter, tensor prep) stay in the tiling module; the tiled per-image function moves
  into the scoring module and loses public status.
- **Records are plain dicts** in the exact shape the runner consumes today: row, score,
  anomaly map, latency. The map is always present at native/working resolution; the runner
  keeps it only for the maps sample and discards it otherwise (CSV stores the max).
- **Warmup rule unified: the first scored image of a bucket is warmup (NaN latency)** in
  both modes; the per-batch amortized timing of the old global branch disappears.
  Latency measures model forward + k-NN scoring + map aggregation only — decode, rotation
  warp, crop, resize and tensor prep are excluded (the prep-time rule exemption).
- **The runner keeps orchestration**: row splitting, crop-fallback filling, bank fit/load,
  bucket looping, artifact writing, metrics. It calls the seam once per bucket and does not
  touch feature extraction or maps itself.
- **Artifacts and their schema do not change**: scores.csv, maps, metrics and the run
  config keep their current shape; only the provenance of the numbers moves behind the
  seam.

## Testing Decisions

- **A good test asserts external behavior only, through the one new seam** — records in,
  records out. No test inspects internal helpers, no GPU, no dataset tree: a fake
  fixed-feature extractor and a tiny synthetic memory bank on CPU.
- **Modules tested:** the scoring function for both modes — record shape; warmup NaN on
  the first record of a bucket in both modes; tiled canvas max-aggregation and top-k image
  score; global map smoothing honoring sigma; latency non-NaN from the second image on.
- **Prior art:** the bank-recipe suite (`.scratch/bank-recipe/spec.md`) establishes the
  pattern: CPU tensors, fake extractor, one seam per test.

## Out of Scope

- Artifact writing, maps sampling, metrics and the run config (stay the runner's, unchanged).
- The image-prep module (candidate 1): the seam still receives rows with prep decided; the
  prep-time rule keeps its current scattered adapters until that candidate lands.
- Region masks and the regional notebook (candidate 4 / its own approved spec).
- Threshold and go/no-go logic (candidate 5), manifest intake (candidate 6).
- Any change to scores: same cfg + same bank produce the same numbers (the warmup rule
  change affects only which records carry NaN latency).
- Bank identity: covered by the bank-recipe spec; the two specs are independent and either
  order works, though bank-recipe is ready first.

## Further Notes

- The regional-study spec's mandated copy of the runner's scoring lines is superseded:
  stage A scores through the seam and keeps the maps; its reference to the tiled per-image
  function becomes a reference to the seam.
- Uses **bank recipe** and **prep-time rule** as defined in `GLOSSARY.md`; "scoring" keeps
  its established meaning (per-image anomaly score + map against a memory bank).
