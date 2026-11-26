# Spec — The prep-time rule gets an owner (preprocessing module)

Data: 2026-11-26 · Provenienza: architecture review 2026-11-26 (candidate 1) + grilling (Q1–Q6, tutte confermate)
Status: ready-for-agent

---

## Problem Statement

Every pixel consumer in the study — the PatchCore dataset, the tiled scorer, the pixel
baseline, the notebooks — must prepare each image the same way: decode, canonical rotation
to the bolt-hole orientation, registered crop, optional resize. That prep-time rule is a
single study concept, but no module owns it. Today four shallow adapters each re-implement
a slice of it with different interfaces: the dataset re-derives the crop from the raw
columns, the tiling loader takes crop and rotation as separate optional parameters, one
notebook's crop helper hardcodes the frame dimensions, another notebook has a second crop
helper with rotation support. The fact that crop columns may be missing (the NaN sentinel)
leaks into every consumer, and one notebook's variant omits the guard entirely. A framing
fix must be re-applied by hand in four places; understanding one concept means reading
three modules and two notebooks.

## Solution

One module owns the prep-time rule for pixels: `load_frame(path, row, *, rotation=False,
crop=True, resize=None)` → grayscale array. Decode, canonical rotation, crop and optional
square resize behind one small interface, composed from the framing module's pieces. The
dataset, the tiled scorer and the notebooks become thin adapters at the same seam; the
last step (normalization to tensor) stays with each consumer, since only they know their
output format. The rule stops being documented in three docstrings and starts being one
function.

## User Stories

1. As a researcher, I want every consumer to prepare images through one function, so that a framing fix lands once and applies everywhere.
2. As a researcher, I want the crop NaN sentinel handled in one place, so that an unmeasured row can never crash one consumer and silently pass through another.
3. As a researcher, I want rotation applied identically for bank fitting, tiling and the baseline, so that rotation experiments compare the same warp.
4. As a notebook author, I want to replace my hand-written crop helper with a call, so that my cells stop hardcoding frame dimensions.
5. As a notebook author, I want crop and rotation as explicit flags, so that a cell's prep is visible in one line.
6. As a maintainer, I want the dataset's external interface unchanged, so that the runner and regional spec keep working untouched.
7. As a maintainer, I want the tile tensor construction to stay with the tiling side, so that normalization constants don't leak into the prep module.
8. As a maintainer, I want the aligned warp to stay in the framing module, so that the framing pipeline version keeps covering measurement plus warp as one unit.
9. As an experimenter, I want prep tests with tiny synthetic images, so that crop clamping, sentinel handling and rotation are caught without the dataset tree.
10. As an experimenter, I want a passthrough test for rotation-off, so that no consumer accidentally warps when it shouldn't.
11. As an agent implementing the regional study, I want one prep entry point, so that the baseline and stage-B tile pipelines provably share the same decode/rotate/crop path.

## Implementation Decisions

- **One new module, one public function:** `load_frame(path, row, *, rotation=False,
  crop=True, resize=None) → grayscale numpy array`. The seam ends at the grayscale array
  plus optional square bilinear resize; normalization and tensor construction stay with
  the consumers (dataset tensor path, tile tensor helper, baseline arrays).
- **Composition, not absorption:** the function calls into the framing module for the
  canonical-rotation warp, the crop accessor and the frame dimensions. The warp stays in
  framing so the framing pipeline version keeps covering measurement + warp as one unit;
  the prep module adds no version of its own (it has no free parameters beyond its
  arguments).
- **All four adapters collapse onto the seam, no compatibility shims:**
  - the dataset's per-image method becomes a prep call followed by normalize-to-tensor;
    its constructor interface is unchanged;
  - the tiling module's gray loader is deleted; its callers (the scoring seam, the
    regional tile path) call the prep function directly;
  - both notebooks' crop helpers are deleted; notebooks call the seam;
  - the runner's defensive crop-fallback re-application stays in the runner: rows arrive
    at the seam with prep columns already resolved.
- **Crop semantics:** `crop=True` reads the row's registered rectangle through the framing
  crop accessor (which owns the NaN sentinel) and clamps to frame bounds; `crop=False`
  skips cropping entirely. Rotation reads the row's registered angle through the framing
  warp, which already owns the angle-0 fallback for unregistered rows.
- **Naming split, recorded:** the module is named after the CV-standard term
  (preprocessing); the domain concept remains the prep-time rule as defined in
  GLOSSARY.md — prose and specs keep saying prep-time rule.

## Testing Decisions

- **A good test asserts external behavior only, through the module's function:** tiny
  synthetic PNGs written to a temporary directory in the test; no GPU, no dataset tree,
  no real frames.
- **Cases:** rotation warp about the measured piece center moves pixels as geometry
  predicts; crop honors the row's rectangle and clamps at frame bounds; a NaN crop means
  no crop; resize yields the exact square; rotation-off is a passthrough decode; the
  fill of warped-out regions comes from the image's own background (never black).
- **Prior art:** the bank-recipe, scoring-seam and pixel-baseline suites (pytest, CPU,
  synthetic inputs, one seam per test).

## Out of Scope

- Normalization constants and tensor construction (stay with the dataset and the tiling
  side, exactly as today).
- Any change to what the prep-time rule does: same decode, same warp, same crop, same
  resize — only the ownership moves.
- The framing measurement pipeline and its version bump discipline (untouched).
- Mask geometry (owned by the pixel-baseline spec) and scoring aggregation (owned by the
  scoring-seam spec); those specs' consumers simply call this seam for their frames.
- Artifact writing, banks, thresholds, manifest intake (other candidates/specs).

## Further Notes

- Sequencing: independent of the three published specs (bank-recipe, scoring-seam,
  pixel-baseline); consumers of the prep-time rule switch to this seam as each lands.
- The scoring-seam spec's latency rule already excludes prep from timing; this module is
  the thing being excluded — no metric changes.
- GLOSSARY.md already defines the prep-time rule; the module/concept naming split decided
  in grilling is recorded here so future readers don't reconcile them by accident.
