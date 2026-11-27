# Spec — Two-ring regions (`anelli`) and the night's best PatchCore configs in the regional notebook

Data: 2026-11-27 · Provenienza: grilling (Q1–Q16, tutte confermate dall'utente) + night run 20261126–27 (`poc_output/night_20261126_224213_summary.csv`)
Status: ready-for-agent

---

## Problem Statement

The regional study on the forate condition still scores with the four-region geometry
designed before the last night of experiments (faccia, anello, bordino, satellite
exclusion). The user's interest has narrowed to the two bordi only — the outer ring of
the piece and the rim of the central hole — and as a geometric ring each, not a
content-detected component: a dark-component mask can be dragged around by the very
defect it is supposed to catch. Meanwhile the notebook rescores a bank whose recipe
(`c4notiles`) is neither of the two configurations the night's summary crowned: the
best-AUROC config (c6) and the best-recall config (c4g1696). Comparing mask conclusions
on a stale geometry and a stale bank means the study's numbers do not transfer to the
configuration that will actually ship.

## Solution

The region system shrinks to two geometric rings about the piece center —
`anello_esterno` (the existing outer ring, renamed) and `anello_interno` (new, hugging
the measured central-hole rim) — plus the unchanged satellite exclusion, with one
composed scoring variant `anelli`. The regional notebook scores `max`, `masked_topk`
(inside the new valid mask) and `region_anelli`, with the QC columns reduced to
`valid_empty` and `square_crop`, and switches method configuration through one knob
between the two night configurations, reusing their banks exactly as fit — rescore
only, no refit. The other notebooks and the domain documents move to the same language.

## User Stories

1. As a researcher, I want the region set reduced to the two bordi I care about (outer ring + central-hole rim), so that every score the study prints refers to geometry that can actually carry the defects I hunt.
2. As a researcher, I want the internal bordo to be a geometric ring about the piece center (fractions of the measured piece radius), so that a defect on the hole rim cannot drag its own mask.
3. As a researcher, I want the internal ring's band calibrated to the measured hole rim (hole edge ≈ 0.25 r), so that the scored pixels are the rim surface where drilling bave appear.
4. As a researcher, I want the outer ring renamed `anello_esterno` next to `anello_interno`, so that the inner/outer pair reads unambiguously at every call site.
5. As a researcher, I want `faccia` and the content-based `bordino` deleted from the module, so that no rerun can silently resurrect geometry I no longer trust.
6. As a researcher, I want exactly one composed scoring variant `anelli`, so that the headline mask is defined once in the module and cannot drift between notebooks.
7. As a researcher, I want the satellite exclusion kept on both rings, so that the four rotating bolt holes never pollute a region score.
8. As a researcher, I want the notebook's scores reduced to `max`, `masked_topk` and `region_anelli`, so that the tables I read answer the only questions I have left.
9. As a researcher, I want `masked_topk` computed inside the new valid mask (`anelli`), so that the robust score follows the current region set instead of the retired union.
10. As a researcher, I want the QC columns reduced to `valid_empty` and `square_crop`, so that the scoring printout warns me about broken masks without the hole-count noise I no longer need.
11. As a researcher, I want the mask-check figure to show exactly the masks in play (two rings + satellites), so that I can eyeball the band calibration before trusting a run.
12. As a researcher, I want the argmax-location taxonomy renamed to the new regions, so that overlay titles and diagnostics speak the same language as the score columns.
13. As a researcher, I want to switch method configuration with a single knob, so that trialing the night's best configs is a rerun, not a rewrite.
14. As a researcher, I want the best-AUROC config (c6) selectable without refitting, so that the night's headline result is reproducible in minutes.
15. As a researcher, I want the best-recall config (c4g1696) selectable without refitting, so that I can compare the ammaccatura-focused bank on identical masks.
16. As a researcher, I want the two night banks reused exactly as fit, so that the numbers I compare are the numbers the night produced.
17. As a researcher, I want the recipe-vs-config assert kept on the switch, so that a wrong bank pairing fails loudly instead of scoring garbage.
18. As a researcher, I want the retired `c4notiles` entry replaced by the night's `c4g1696` design, so that provenance of every compared number is the night run itself.
19. As a researcher, I want the other notebooks' variant calls moved to `anelli`, so that every notebook in the repo speaks one region language.
20. As a researcher, I want the domain glossary updated to the new region terms, so that prose, code and specs use the same words.
21. As a researcher, I want the superseded scratch documents marked as such, so that an AFK agent never implements the retired region set from stale specs.
22. As an AFK agent, I want the ring fractions, hole gray threshold and satellite margin to exist only as canonical module defaults, so that my implementation cannot introduce a second copy of the geometry.
23. As a study lead, I want both trials on the same masks and threshold rule, so that the final config choice is about the detector, not about the harness.

## Implementation Decisions

- **Region set (module).** The region-mask and projection functions return exactly
  three masks: `anello_esterno` (the existing outer ring 0.85–1.06 r about the piece
  center, unchanged geometry, renamed key), `anello_interno` (new geometric ring
  `h_in·r ≤ rr ≤ h_out·r` about the piece center, canonical constants `h_in = 0.21`,
  `h_out = 0.27` — equivalent to 0.85–1.06 × the hole radius, whose outer edge sits at
  ≈ 0.25 r; measured on 24 val-good: hole equivalent radius 170 ± 3 px on piece radius
  ≈ 722 px), and `satellite` (the exclusion union, unchanged machinery, applied to
  every region mask as before).
- **Deletions (module).** `faccia` and the content-based `bordino` (dark component at
  the crop center, dilated) are removed together with their helper, the
  `hole_dilation` parameter and the variants `faccia`, `anello`, `bordi`. The
  projection function loses the nearest-sampling path for the retired mask — both
  remaining regions are geometric, recomputed on the map grid like the outer ring is
  today; the satellite bleed rule (≥ 2σ) is untouched.
- **Variant composition (module).** The canonical composition function accepts only
  `anelli` = `anello_esterno | anello_interno`; any other name raises `ValueError`.
  This stays the single home of the composition — notebooks never hand-compose masks.
- **Notebook scored set.** The regional notebook scores `max` (raw smoothed-map max),
  `masked_topk` (mean of the top-`k` smoothed-map values inside the valid mask, valid
  = `anelli`; `k` = `TOPK_MAP`, derived from the config's input size by the existing
  equal-area rule: 229 at 1696, 47 at 768) and `region_anelli` (smoothed-map max inside
  the `anelli` mask). `region_anelli` is the headline: overlay variant, confound
  variant and the intro table point at it.
- **Notebook QC and check.** QC keeps only `valid_empty` and `square_crop` (and their
  one-line printout). `n_holes` disappears from the mask dict, the mask-check figure
  titles, the score records and the printout; the expected-holes knob goes with it.
  The knob for the retired dilation goes too; the mask keyword set gains `h_in`/`h_out`
  so the check visualizes what is scored. The mask-check figure shows the three masks
  in play; the argmax-location taxonomy becomes (satellite, anello_esterno,
  anello_interno, fuori).
- **Method configuration (notebook).** One `DESIGN_CFG` knob selects from a `DESIGNS`
  dict that derives everything downstream: config (input size, layers, crop, rotation,
  tiling), the poc settings, the design-entry name and `TOPK_MAP`. Two entries, both
  rescore-only against the night's banks:
  - `c6` — input 768, layers (layer1, layer2), crop, no rotation, no tiling;
    sequential coreset 4096, 5 epochs, score sigma 4.0 → night bank
    `bank_forate_c6_07edc3f3.pt` (AUROC 0.8992, F1 0.8457, median 29.5 ms,
    recall ammaccatura 0.441).
  - `c4g1696` — input 1696, layers (layer2, layer3), crop, no rotation, no tiling;
    sequential coreset 8192, 5 epochs, score sigma 4.0 → night bank
    `bank_forate_c4g1696_82e998bd.pt` (AUROC 0.8761, F1 0.7920, median 121 ms,
    recall ammaccatura 0.525).
  No bank is rebuilt or refit: both recipes already exist as banks, and the existing
  recipe-vs-config assert remains the guard. The retired `c4notiles` entry leaves the
  notebook. The ranking rule is the study's official one: AUROC at the FPR target on
  validation-good.
- **Rerun protocol.** One top-to-bottom notebook run per `DESIGN_CFG` value; sections
  stay single-config (no loop) and the cross-config comparison happens on the two
  saved runs. Expected rescoring wall time: minutes per config (rescore of val + test
  buckets only).
- **Other callers.** The experiments notebook and the med-diff baseline notebook move
  their variant calls to `anelli` and register the two night design entries under
  their night names; their historical printed outputs stay untouched.
- **Documents.** The glossary retires the terms Faccia and Bordino and gains
  anello_esterno, anello_interno and anelli; the scratch specs/issues of the
  pixel-baseline and regional efforts get a supersession note pointing here.
- **Deliberately deferred.** The junction configuration L12 at 1696 (`c6g1696`) was
  considered and set aside: it was never tested (the night proved L12 at 768 and L23
  at 1696, not their intersection) and would require a refit; revisit only if both
  trials disappoint.

## Testing Decisions

- Good tests stay black-box and CPU-only: synthetic pieces in, public function out,
  no GPU, no dataset, no real images — the existing suite's style.
- No new seam is introduced. The four existing seams cover the whole change:
  1. **Native masks** — the region-mask function returns exactly the three masks with
     the ring bounds honored (and nothing else in the dict); synthetic pieces pin the
     band edges, including rows without a measured bbox (fallback radius path).
  2. **Projection** — the map-grid masks reproduce both rings' bounds at any input
     size (768 and 1696 shapes) with the satellite bleed rule intact.
  3. **Composition** — the variant function returns the union for `anelli` and raises
     on every retired name (pinning that they cannot come back).
  4. **Bank recipe assert** — the runtime guard of the config switch stays covered by
     its existing tests: a bank whose recipe disagrees with the config fails loudly.
- Prior art: the current region-mask, variant, projection and median-template test
  files (plus their shared synthetic testkit). The med-diff scoring path is exercised
  through the same mask seams, as it is today.
- The notebook sections are verified by execution — the two top-to-bottom reruns and
  the mask-check figure — not by unit tests.

## Out of Scope

- Fitting, refitting or rebuilding any bank (rescore only); the runner and the night
  experiment plan stay untouched.
- The junction config L12 at 1696 (`c6g1696`) and any new design beyond the two night
  entries.
- The non_forate condition in the regional notebook (unchanged scope: forate).
- Run-level robust score pooling (`score_pool` topk/p99 at the runner level — the
  separate robust-score-pooling effort); the notebook's `masked_topk` is a map-level
  column, not a runner change.
- The tiling path and any rotated variant in the regional notebook.
- Producing or committing new experimental results: committed notebook outputs are
  cleared or left as historical, per house rule; the trials run in the user's session.
- Rewriting history in the archive of past runs or their metrics.

## Further Notes

- Comparability warning: `masked_topk` now scores inside `anelli`, so its values are
  not comparable with previous nights' `masked_topk` (the valid mask changed). The
  raw `max` column keeps comparability.
- The internal ring's constants were calibrated on today's measurement (24 val-good
  forate: hole equivalent radius 170 ± 3 px on piece radius ≈ 722; hole edge
  max-distance 180 px ≈ 0.25 r). The band 0.21–0.27 r hugs that edge with the same
  normalized asymmetry as the outer ring (0.85–1.06 × reference radius); the
  mask-check figure is the calibration gate before trusting either trial.
- The c6 config halves the map resolution relative to today's 1696 geometry; the
  small-defect rationale of the hi-res runs is exactly what the two-config trial
  measures, so no conclusion about resolution is baked in here.
- Night provenance for the adopted numbers: `poc_output/night_20261126_224213_summary.csv`
  and the night notebook's own verdict line ("best forate: L12·c6·sequ4096e5 ·
  auroc 0.8992"). The morning rerun of c6 (20261127_101611) already validated the
  bank-reuse path end to end.
- Latency expectation after the switch: c6 ≈ 30 ms/imagen median, c4g1696 ≈ 120 ms —
  both rescore-only; the bank assert failure is the expected symptom of any recipe
  drift, not a bug to fix.

## Comments

**2026-11-27 — emendamento calibrazione (post mask-check su dati veri):** la banda
di `anello_interno` passa da `h_in=0.21, h_out=0.27` a **`h_in=0.235, h_out=0.265`**
= [0.94, 1.06] × il bordo del foro misurato (0.250 r, p5–p95 0.246–0.254 su 213
val-good forate): quasi tutta superficie, piccola coda nel vuoto. Motivo: con
[0.85, 1.06] × il bordo il ~40 % dei pixel della banda cadeva dentro il foro
(l'anello "galleggiava" nello spazio vuoto). Ticket: `issues/08-band-recalibration.md`.

**2026-11-27 — seconda emendamento (mask-check sulla banda [0.94, 1.06]):** la banda
a cavallo del bordo resta sulla smussatura del foro e legge peggio della precedente.
`anello_interno` diventa **`h_in=0.25, h_out=0.34`** = [1.00, 1.36] × il bordo del
foro (0.250 r): tutta superficie, la corona delle bave di trapano con margine.
Ticket: `issues/09-band-recalibration-2.md`.

**2026-11-27 — terzo emendamento (satelliti fuori gioco):** la macchina dei
satelliti esce dal sistema regioni: nessuna esclusione applicata agli anelli,
nessun disco/maschera satellite nelle figure, tassonomia argmax
(anello_esterno, anello_interno, fuori). Giustifica: i dischi dei satelliti
non intersecano le bande su nessuna delle 213 val-good (0/726 overlap) — i
satelliti sono patch fuori dalle maschere degli anelli e non rientrano nello
score. Ticket: `issues/10-drop-satellites.md`.

**2026-11-27 — quarto emendamento (anello esterno + overlay):** `r_in` dell'anello
esterno alza da 0.85 a **0.90** (banda 0.90–1.06 r: prende troppa parte interna del
disco). Nell'ultima cella (overlay) si rimuove il marcatore "+" del max della
variante (copre il difetto, anche nello zoom); la selezione dei falsi allarmi resta
i peggiori good(val) per `region_anelli` (già presenti). Ticket:
`issues/11-outer-ring-overlay.md`.
