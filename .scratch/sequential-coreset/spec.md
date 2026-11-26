# Spec — Sequential coreset mode for the memory bank

Status: ready-for-agent

Derived from the grilling session on integrating the sequential coreset building of
"Sequential PatchCore: Anomaly Detection for Surface Inspection using Synthetic
Impurities" (arXiv 2501.09579, §IV) into the Area1 PatchCore POC.

## Problem Statement

As a researcher running the Area1 PatchCore study, I fit every memory bank by extracting
all patch features, then throwing away most of them through a uniform random per-image
sample whose only purpose is to make the pool fit in RAM/VRAM before the greedy
farthest-point coreset runs. This bothers me three ways:

- the pool cap makes bank content depend on the GPU model that ran the fit (the cap is a
  fraction of total VRAM), so the same bank recipe does not produce the same bank on
  different hardware;
- the random sample is coverage-blind: it can waste pool slots on redundant patches and
  drop rare ones before the coreset ever sees them;
- the whole pool must materialize in memory, so high-resolution (tiled) fits live under
  RAM guards that constrain the study.

The referenced paper shows a coreset can be built sequentially — the bank is the only
structure ever held in memory — with a replacement rule that keeps expanding the nominal
zone while keeping coverage uniform.

## Solution

Add the paper's sequential coreset building as a second, opt-in coreset mode next to the
existing FPS mode, selected by the bank recipe. A sequential-mode fit streams patch
features through a builder that appends until the coreset reaches a fixed absolute size,
then keeps replacing the least-informative coreset point whenever a new patch is farther
from the coreset than the coreset's own closest pair. Multi-epoch fitting with early
stopping mitigates order dependence. No patch pool ever exists: RAM/VRAM pool guards and
random per-image sampling disappear in this mode, bank content becomes a deterministic
function of the data and the bank recipe, and the smaller absolute bank size makes
scoring faster. The FPS path stays untouched, so both modes can be compared on the
identical experiment matrix, and the go/no-go verdict decides whether sequential becomes
the default.

## User Stories

1. As a researcher, I want to select the sequential coreset building via a bank-recipe
   mode flag, so that I can compare it against FPS without giving up the existing path.
2. As a researcher, I want FPS to remain the default mode until sequential proves
   itself, so that no existing experiment changes behavior under me.
3. As a researcher, I want every bank to carry its coreset mode in its bank recipe, so
   that two banks with the same recipe remain interchangeable and a sequential bank can
   never be silently loaded where an FPS bank was expected.
4. As a researcher, I want the recipe to record the coreset size and epoch cap instead
   of a pool ratio, so that the bank identity is an absolute number I can reason about
   across conditions with different train-set sizes.
5. As a researcher, I want inapplicable recipe keys stored as explicit not-applicable
   values rather than dropped, so that recipe completeness checking keeps working with
   one schema for both modes.
6. As a researcher, I want the bank cache key to change automatically when the recipe
   schema or mode changes, so that stale banks can never be reused and everything refits
   exactly once without manual cleanup.
7. As a researcher, I want a sequential fit to hold only the coreset (plus its pairwise
   distance matrix) in memory, so that high-resolution fits stop living under pool RAM
   guards.
8. As a researcher, I want the sequential bank content to be independent of the GPU
   model, so that the same data and recipe produce the same bank on any machine.
9. As a researcher, I want the fill phase to take patches in manifest order, so that a
   fit is reproducible from the manifest alone.
10. As a researcher, I want multiple fit epochs with early stopping when an epoch
    produces no replacements, so that order dependence is mitigated the way the paper
    does it.
11. As a researcher, I want a hard cap on epochs, so that fit time is bounded even if
    replacements keep churning.
12. As a researcher, I want the replacement rule implemented exactly as published
    (strict fp32 comparison, replace the lower-index member of the closest pair), so
    that study results map cleanly onto the paper.
13. As a researcher, I want a train set smaller than the coreset size to simply become
    the whole coreset, so that tiny fits do not crash or misbehave.
14. As a researcher, I want post-fit counters (final bank size, total patches seen,
    replacements made, epochs run) in the bank meta, so that I can see what the builder
    actually did without reading its code.
15. As a researcher, I want coreset mode, size and epoch cap as study-level constants,
    so that sweeping them is a matter of passing a different study configuration, not
    rewriting experiment designs.
16. As a researcher, I want to sweep coreset sizes {2048, 4096, 8192} alongside FPS on
    the identical experiment matrix, so that the mode decision rests on the study's own
    go/no-go criteria.
17. As a researcher, I want sequential-mode banks to require non-inferiority on the
    go/no-go (AUROC ≥ 0.95, recall ≥ 90 % per defect family, FPR ≤ 2 % on
    validation-good) at equal or better scoring latency before becoming the default,
    so that the study's acceptance verdict, not enthusiasm, flips the default.
18. As a researcher, I want a smaller bank to show up as faster scoring, so that the
    latency rule in the scoring seam benefits from the mode instead of hiding the cost.
19. As a researcher, I want tiled fits to go through the same sequential builder once
    the global path is validated, so that the mode parity does not fork into two
    implementations.
20. As a researcher, I want a tiled experiment combined with the sequential mode to
    fail loudly until tiled support lands, so that I never get a silent FPS fallback
    masquerading as sequential.
21. As a researcher, I want scoring, operating-threshold setting and evaluation to be
    completely untouched by the mode, so that mode comparisons isolate the coreset
    builder as the only difference.
22. As a researcher, I want the new keys rejected by name on recipe mismatch, so that a
    refit instruction tells me exactly which fit knob drifted.
23. As an agent implementing this feature, I want the builder exposed as a seam that
    consumes a patch stream, so that both fit paths feed it without the builder knowing
    about loaders, tiles or the dataset tree.
24. As an agent implementing this feature, I want CPU-only black-box tests with tiny
    synthetic feature streams, so that the suite runs anywhere without the dataset tree
    or a GPU.
25. As a researcher revisiting this POC later, I want the mode architecture to leave
    room for coreset melding as a follow-up, so that merging banks from different runs
    does not require revisiting the builder.

## Implementation Decisions

- **Recipe schema (flat, always-present).** The bank recipe grows three keys:
  `coreset_mode` ("fps" | "sequential"), `coreset_size`, `coreset_epochs`. The recipe
  stays one flat dict where every key is always present; keys that do not apply to the
  selected mode are stored as explicit not-applicable values (`coreset_ratio`,
  `pool_seed`, the GPU/CPU pool caps and the VRAM fraction become null on sequential
  banks; `coreset_size`/`coreset_epochs` become null on FPS banks). The recipe key set
  grows from 17 to 20 keys; the completeness check ("every key present, null is a
  legitimate value") and the field-by-field comparison keep working unchanged.

- **Bank identity and caching.** The bank cache key already hashes the full recipe, so
  the schema growth invalidates every cached bank exactly once and mode/size/epoch
  changes produce new keys automatically. A recipe mismatch on load names the differing
  fields including the new ones and instructs to refit.

- **New seam: the sequential builder.** One new module-level seam beside the greedy
  coreset: it consumes an iterable of per-batch patch-feature tensors (the converged
  boundary of both fit paths) plus the recipe and a device, and returns the bank tensor
  and the finalized meta. It never sees loaders, extractors, tiles or the dataset tree.

- **Builder algorithm (paper-literal).** Fill phase: append incoming patches, in stream
  order, until the coreset reaches `coreset_size`. Replace phase: maintain a dense fp32
  pairwise-distance matrix of the coreset on the compute device, built once at fill;
  for each incoming patch compute its nearest-neighbor distance against the coreset
  with the existing chunked k-NN helper; replace when that distance strictly exceeds
  the coreset's minimum pairwise distance (fp32, no epsilon), targeting the
  lower-index member of the argmin pair; recompute the replaced point's row/column with
  one GEMV and rescan the matrix for the new argmin pair. Epochs: repeat passes until
  an epoch makes zero replacements, capped at `coreset_epochs` (default 5, matching the
  paper). Edge: fewer total patches than `coreset_size` — the coreset is all patches
  and the replace phase never runs.

- **Amendment (ticket 06): chunked replace phase.** The replace phase evaluates
  incoming patches in chunks: NN distances for a chunk come from one GEMM against
  the bank (the bank only changes on a replacement), the next replacing patch is
  found with one host sync, and after a replacement only the replaced column is
  recomputed for the rest of the chunk. The rule, the decision order and the strict
  fp32 comparison are unchanged; only how the NN distances are computed changes, so
  fp32 rounding could in principle flip a near-tie. That was accepted after identical
  banks were measured on the RTX 3080 Ti (bench_sequential_coreset.py). Random
  projection stays out of scope: after chunking it saves seconds per epoch and
  would make the decisions approximate.

- **Capacity bound accepted.** The distance matrix is |M|² fp32: 67 MB at 4096, 268 MB
  at 8192 — this is why the coreset size is an absolute number and the sweep caps at
  8192. No fp16, lazy recomputation or approximate-NN structure.

- **Fit dispatch.** The memory-bank fit keeps its public interface (extractor, loader,
  recipe) and dispatches on the recipe's coreset mode: FPS keeps the current pool +
  random per-image sampling + greedy farthest-point path with its pool caps; sequential
  feeds extracted patch batches straight into the new builder. The pool guards and pool
  seed are only meaningful for FPS.

- **Meta counters.** A sequential bank's post-fit meta adds `bank_patches` (final
  coreset size, ≤ `coreset_size`), `patches_seen` (total patches streamed —
  deliberately not reusing the FPS counter name, whose meaning is a capped pool),
  `replacements` and `epochs_run`.

- **Study configuration.** `coreset_mode` (default "fps"), `coreset_size` (default
  4096) and `coreset_epochs` (default 5) live as study-level constants next to the
  existing coreset ratio and pool guards. Sweeping happens by passing modified study
  configurations into the experiment runner; experiment-design entries and their
  validation are untouched — design entries stay prep-only.

- **Determinism.** A sequential bank is a pure function of the manifest-ordered training
  data and the recipe — no seeded RNG, no GPU-dependent pool cap. Order dependence
  (acknowledged by the paper) is mitigated by multi-epoch early stopping; manifest order
  is already deterministic in this repo.

- **Scoring untouched.** Scoring, map aggregation, the latency/warmup rule and
  evaluation are mode-agnostic: the bank is a tensor and the k-NN scoring path already
  chunks against it. Smaller sequential banks speed scoring up as a side effect.

- **Tiled parity (step 2).** The tiled fit loop reuses the same builder seam by feeding
  tile patch batches. Until step 2 lands, a tiled experiment with sequential mode fails
  loudly (not-implemented), never falls back to FPS silently.

- **Default flip gated.** FPS stays the study default at merge. The default flips to
  sequential only after the validation protocol (Further Notes) passes.

## Testing Decisions

- **What makes a good test here.** Black-box through the public seams only — recipe
  builder, recipe → fit → save → load → score, and the new builder seam — asserting on
  externally observable behavior (meta, bank shape, scores, raised errors) and never
  inspecting internals. CPU-only, tiny synthetic tensors, fake extractors, no dataset
  tree, deterministic fixtures; pytest with the repo's mini fallback. This matches the
  stated philosophy of the existing seam tests.

- **Recipe identity seam.** New keys round-trip through the recipe builder; the exported
  key set grows to 20 and every builder output carries it; inapplicable keys are null
  on each mode; completeness check still fails loudly listing missing keys.

- **Fit / save / load / score seam.** With a fixed fake extractor and synthetic loader:
  a sequential-mode fit yields a bank of at most `coreset_size` patches; two fits from
  the same inputs produce bit-identical banks; save/load round-trips with equal scores
  and identical meta; loading with a mismatched recipe (including a changed
  `coreset_size` or `coreset_mode`) names the drifted fields; the meta counters are
  present and consistent (`bank_patches` ≤ `coreset_size`, `patches_seen` ≥
  `bank_patches`).

- **Sequential builder seam (direct).** With tiny crafted feature streams exercising
  the oracle arithmetic independently of the code: fill-only behavior when the stream
  is smaller than `coreset_size`; a stream where a distinctive patch must replace a
  member of the coreset's closest pair and a near-duplicate patch must not;
  replacement updates reflected in subsequent decisions; early stopping after an
  epoch with zero replacements; epoch cap honored; counter values match a
  hand-computed trace. The fake-extractor and synthetic-loader fixtures from the
  bank-recipe tests are the prior art; the synthetic-bank style of the scoring-seam
  tests covers the score side.

- **Not unit tests.** The go/no-go non-inferiority comparison is an experiment-matrix
  run on real data (the study's own artifacts: metrics per run), not a unit test —
  the dataset tree is not available in test environments.

## Out of Scope

- Coreset melding and any cross-bank merging (explicit follow-up; the builder seam is
  shaped to allow it later).
- Continual / on-the-fly bank updates with new good images.
- Data augmentation over epochs (the paper's other benefit of sequential fitting).
- Feature caching to disk to avoid multi-epoch forward passes.
- Random sparse projection (the paper dropped it too).
- Any change to scoring, map aggregation, the latency/warmup rule, the operating
  threshold rules or evaluation.
- Replacing or deleting the FPS/pool path.

## Further Notes

- **Rollout is two steps by decision (grilling Q5).** Step 1: global fit path through
  the new seam, tiled experiments with sequential mode failing loudly. Step 2: tiled
  loop feeds the same seam. Both steps are part of this feature; step 2 lands after
  step 1 is validated.
- **Validation protocol (grilling Q7).** Re-run the existing experiment matrix with
  both modes and coreset sizes {2048, 4096, 8192} via modified study configurations.
  Acceptance for sequential: non-inferior go/no-go (AUROC ≥ 0.95, recall ≥ 90 % per
  defect family, FPR ≤ 2 % on validation-good) at equal or better median/p95 scoring
  latency. Train-set size per condition is currently unknown — fit time is measured
  directly during this run. Only on acceptance does the study default flip to
  sequential.
- **One-time migration cost.** The recipe schema growth invalidates all cached banks;
  they refit automatically on the next run (accepted in grilling Q1).
- **Paper deltas.** The paper used coreset size 2048 and MobileNet features; this study
  defaults to 4096 and keeps its own backbone/layers — the mode is independent of the
  feature extractor. The paper's dense distance matrix is kept as-is (simplicity was
  the paper's own stated reason).
