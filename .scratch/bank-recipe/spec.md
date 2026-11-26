# Spec — The memory bank carries its own recipe (bank identity deepening)

Data: 2026-11-26 · Provenienza: architecture review 2026-11-26 (candidate 2) + grilling (Q1–Q11, tutte confermate)
Status: ready-for-agent

---

## Problem Statement

A memory bank may only be scored with images prepared exactly the way its training data
was prepared, and fit parameters (ratio, seed, pool caps) must match too. Today a bank
records almost none of that. Rotation is not in the bank meta at all; the resolved crop
side is not recorded; the cache key ignores crop margin/mode and tile pad; and loading
validates only three fields (backbone, layers, tiling). Reusing or scoring a bank with
mismatched prep therefore fails silently, and the error surfaces as inexplicable metrics
(an off-distribution bank, degraded recall) instead of a load-time refusal.

The approved regional-study spec had to write this gap down as human vigilance: "the crop
margin must be 120", "load_bank validates backbone/layers/tiling but NOT rotation — don't
trust it, set it by hand", "the c4 bank is fit on unrotated tiles — don't pass align_row".
The bank's identity lives in the reader's head instead of in the bank.

## Solution

Every memory bank carries its **bank recipe**: the complete identity of the bank,
recording the prep-time rule its data was prepared under (backbone, layers, tiling,
rotation, geometry, crop geometry, tile pad, framing pipeline version) and its fit
parameters (coreset ratio, pool seed, pool caps). The cache path is derived from the
recipe, so meta and cache key can never disagree. Loading a bank completeness-checks the
saved recipe and, when the caller supplies an expected recipe, compares field by field and
fails loudly naming every mismatch. Pre-recipe banks are deleted once; the next GPU fit
rebuilds them under the new identity. From then on, "wrong bank for this prep" is
unrepresentable rather than remembered.

## User Stories

1. As a researcher, I want every saved bank to record the prep-time rule it was fit under, so that I can trust a bank to be scored only with matching prep.
2. As a researcher, I want rotation recorded and validated in the recipe, so that scoring unaligned frames against a rotation-fit bank (or vice versa) is impossible.
3. As a researcher, I want the resolved crop side recorded in the recipe, so that a crop-margin mistake produces a load-time error instead of silently degraded metrics.
4. As a researcher, I want tile geometry and tile pad in the recipe, so that a tiled bank can never be reused across tile configurations.
5. As a researcher, I want `load_bank` to refuse any bank whose saved recipe is incomplete, so that partial or legacy banks can't slip through validation.
6. As a researcher, I want a recipe mismatch to name every differing field with got/expected values, so that I know exactly which knob diverged without inspecting files.
7. As a researcher, I want a load failure to tell me to refit, so that recovery from a mismatch is obvious.
8. As a researcher, I want the bank cache key derived from the recipe, so that changing any prep or fit knob automatically produces a fresh bank key.
9. As a researcher, I want the cache key to remain stable when nothing that matters changed, so that banks keep being reused across runs of identical configs.
10. As a notebook author, I want to build the recipe with one call from the design entry and study constants, so that I cannot drift the cache key away from the saved meta.
11. As a notebook author, I want to read a loaded bank's recipe, so that I can see the full fit identity of the bank I am about to score.
12. As a maintainer, I want the framing pipeline version inside the recipe, so that a bank proves which framing version fit it instead of relying on a version bump remembered outside.
13. As a maintainer, I want pre-recipe banks deleted rather than special-cased, so that no validation hole lingers for old artifacts.
14. As a QA reviewer, I want the run's config to record the recipe, so that an audit shows the full identity of every bank a run depended on.
15. As an experimenter, I want bank-identity tests that run on CPU with synthetic tensors, so that identity regressions are caught without a GPU or the dataset tree.
16. As an experimenter, I want a fit→save→load→score round-trip test, so that any change that makes a reloaded bank score differently is caught immediately.
17. As an experimenter, I want determinism and sensitivity tests for the cache key, so that equal recipes yield equal keys and any recipe change yields a new one.
18. As an agent implementing future changes, I want the identity contract enforced at the loading interface, so that refactors of framing or prep cannot reintroduce silent staleness.
19. As a maintainer, I want the test suite runnable with one command, so that verification is a habit rather than a chore.

## Implementation Decisions

- **Recipe = full bank identity.** One value, built once per run, containing:
  - *Prep-time rule:* backbone, layers, tiling, rotation (always present; `False` for
    tiled entries, which have no rotation-registered scoring), geometry (input size for
    global entries; tile size and stride for tiled ones), crop mode + crop margin +
    resolved crop side at fit time (`None` when the condition uses content-mode or no
    crop), tile pad (tiled), framing pipeline version.
  - *Fit parameters:* coreset ratio, pool seed, GPU/CPU pool caps.
  - Completeness means all recipe keys present (values may legitimately be `None`).
- **The recipe builder lives in the memory-bank module**, as a plain function taking
  explicit values (no dependency on study-constant objects); it defaults the pipeline
  version from the framing module, which it already depends on.
- **`load_bank` replaces its expected-meta parameter with an expected recipe.** It first
  completeness-checks the saved meta, then compares recipe-vs-recipe field by field; on
  mismatch it raises once, listing every differing field with got/expected, and instructs
  to refit. No legacy alias, no per-field partial validation.
- **Fit stores the recipe as the bank meta**, adding the post-fit derived counters
  (pool patches, bank patches) on top. Both fit paths (global loader and tiled pool)
  produce the same meta shape.
- **The cache path is hashed from condition, name, the sorted training file list and the
  recipe** — the previous hand-maintained field list is deleted, removing the possibility
  of meta/key drift.
- **The runner builds the recipe once per run** from the design entry, the study
  constants and the resolved crop rectangle, and passes the same value to the cache path,
  the fit and the load; it also records the recipe in the run's config file.
- **All existing bank files are deleted** as part of implementation. The next GPU run
  refits; this is accepted and intentional.
- **pytest is added to the environment**, and a `just test` recipe runs the suite.

## Testing Decisions

- **A good test asserts external behavior only**, through exactly two seams:
  1. the bank-identity interface of the MemoryBank module: recipe builder → fit →
     save → load (with expected recipe) → score;
  2. the existing cache-path function of the runner.
  No test inspects meta internals, no GPU, no dataset tree; banks are tiny float tensors
  on CPU and the extractor is a fake that emits fixed features.
- **Modules tested:** the recipe builder (round-trip, defaults); `load_bank` (completeness
  rejection; per-field mismatch reporting; successful match); a fit→save→load→score
  round-trip asserting identical scores from the reloaded bank; the cache path
  (determinism for identical recipes, a new key on any recipe-field change).
- **Prior art:** none — this is the repo's first test suite; the spec introduces pytest
  and the `just test` entry point.

## Out of Scope

- Deriving scoring-time prep *from* the loaded recipe (the next deepening: the scoring
  seam; here callers still construct prep themselves).
- Any change to what a bank contains or how it is scored: identical inputs produce
  identical banks; the only content change is the one-time refit of deleted banks.
- The scoring-seam, image-prep, region-mask, threshold and manifest-intake deepenings
  (other candidates from the same architecture review).
- The regional notebook itself (its own approved spec exists; this deepening removes the
  pitfalls its §7 documented).
- Backward compatibility with pre-recipe banks (deleted by decision).

## Further Notes

- Domain terms **bank recipe** and **prep-time rule** were added to `GLOSSARY.md` as part
  of the design session; use them in code, docs and error messages.
- This spec supersedes the human-vigilance pitfalls in the regional spec's §7.1–7.2 and
  §7.7: after implementation, those traps are enforced by the loading interface instead of
  remembered.
