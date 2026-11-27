# Spec — Robust image-score pooling: topk / toppct / reweight

Data: 2026-11-27 · Provenienza: grilling 2026-11-27 (Q1–Q6 confermate, Q7–Q8 confermate) + analisi heatmap coda good + lettura delle tre implementazioni di riferimento (anomalib, patchcore-inspection di Amazon, AnomalyDINO)
Status: ready-for-agent

---

## Problem Statement

Lo score immagine del percorso globale è il `max` della mappa di anomalia: basta un solo
patch rumoroso a decidere un'immagine intera. Guardando le heatmap della notte, gli outlier
good sistematici (due immagini sopra soglia in 22 run su 24) hanno aree calde locali che il
max trasforma in falsi positivi persistenti, e questo tiene la soglia alta tagliando il
recall delle classi deboli (bave). Oggi non esiste alternativa di aggregazione da provare:
cambiare il metodo di scoring richiede toccare a mano la riga del `max` nel modulo scoring.

## Solution

L'aggregazione dello score immagine diventa un knob del POC: `score_pool` con quattro
modalità — `max` (default, comportamento attuale), `topk` (media dei k pixel più caldi),
`toppct` (media del top `score_toppct`% dei pixel, replica esatta di AnomalyDINO) e
`reweight` (il patch più caldo viene confermato dal contesto del suo feature embedding,
come il reweighting di anomalib). Il blocco G della sweep notturna confronta le tre
modalità robuste sulle config campionesse di entrambe le condizioni; il day-run con il
nuovo filtro `condition:blocco` dà la risposta in ~20 minuti senza aspettare la notte.

## User Stories

1. As a POC operator, I want to select the image-score aggregation (`max`, `topk`,
   `toppct`, `reweight`) as a config knob, so that I can sweep scoring methods without
   touching scoring code.
2. As a POC operator, I want `toppct` to reproduce AnomalyDINO's `mean_top1p` exactly
   (mean of the hottest 1% of map pixels), so that my results are comparable with the
   published method.
3. As a POC operator, I want the `reweight` pool to reproduce anomalib's contextual
   reweighting (num_neighbors=9), so that a hot patch whose backbone feature is actually
   well-covered by the bank gets down-weighted instead of firing a false alarm.
4. As a POC operator, I want `max` to remain the default, so that every existing config
   and all previous runs keep their semantics bit-for-bit.
5. As a POC operator, I want the `p99` pool removed from the sweep, so that the comparison
   stays between the methods that reference implementations actually use.
6. As a POC operator, I want the robust-pool runs to hit the bank cache, so that sweeping
   pools costs only rescoring minutes and never a bank refit.
7. As a POC operator, I want a block G in the night plan with the three robust pools on
   the champion configs of both conditions, so that tonight's run answers the robustness
   question on data that matters.
8. As a POC operator, I want to launch a single block of the plan for one condition
   (e.g. only G on forate), so that I can get same-day feedback without re-running the
   whole plan.
9. As a POC operator, I want the summary CSV to carry the pooling columns, so that runs
   with different pools are distinguishable in the leaderboard and never silently compared.
10. As a POC operator, I want the threshold logic untouched (val-good quantile at the FPR
    target), so that pool comparisons use the same operating-point rule on whatever score
    scale the pool produces.
11. As a POC operator, I want the two systematic good outliers to be the success signal,
    so that "the pool works" means they drop below threshold without scrap recall loss —
    and if they don't, I know the noise is not punctual and the borderline/dirty-data route
    is the right one instead.
12. As an analysis-notebook consumer, I want new-pool runs to appear in index, leaderboard
    and heatmaps without notebook edits, so that no analysis code is coupled to the pool
    choice.
13. As a future maintainer, I want the bank file format and the bank recipe untouched by
    the scoring knobs, so that bank identity and cache semantics stay single-sourced in the
    bank-recipe spec.
14. As a future maintainer, I want the reweighting's extra bank searches to live behind
    the existing scoring seam, so that tiled/global dispatch and the warmup/latency rules
    stay in one place.
15. As an agent running the night sweep, I want the block G placed before the long-epoch
    block F, so that a deadline skip hits the least valuable entries first.

## Implementation Decisions

- **Pooling in the scoring module** — new `pool_score(map, poc)`: `max` → map max (current
  behavior); `topk` → mean of the `score_topk` hottest map pixels (`score_topk=100`,
  defect-scale area); `toppct` → mean of the hottest `score_toppct` fraction of map pixels
  (`score_toppct=0.01`, AnomalyDINO `mean_top1p` semantics); `reweight` → see below. The
  global path calls `pool_score` instead of the hardcoded map max. The tiled path is
  already top-k over tiles and stays as is.
- **Reweighting (anomalib §2.3)** — pool `reweight`: locate the hottest patch (map argmax),
  take its backbone embedding, find its nearest bank entry, take that entry's
  `num_neighbors=9` support samples in the bank, compute the distances from the hot patch
  embedding to those support samples, weight = `(1 − softmax(distances))[0]`, image score =
  weight × hot patch distance. `num_neighbors` is a fixed constant (9, anomalib default),
  not a knob.
- **`p99` removed** — the quantile pool added in the first robustness pass is dropped from
  `pool_score` and from the sweep: AnomalyDINO's `toppct` covers the same intent by
  averaging the tail instead of taking a single quantile value.
- **MemoryBank search helper** — the reweighting needs the argmin bank index of the hot
  patch and the distances to its NN's support samples: a chunked-search helper is added
  next to the existing min-only helper. Bank file format, bank content and `bank_recipe`
  are untouched; scoring knobs are excluded from the recipe, so the cache key never changes
  (cache hit on every pool sweep).
- **PocConfig** — new fields `score_pool` ("max"), `score_toppct` (0.01); existing
  `score_topk` (100) and `score_sigma` unchanged. Fields are read duck-typed by the
  scoring module and serialized into each run's config by the runner.
- **Night plan block G** — entries: {`topk100`, `toppct`, `reweight`} × {c6 (layer1+2,
  768, sequential 4096 e5) and c4g1024 (layer2+3, 1024, sequential 8192 e5)} — the champion
  config of forate and non_forate. Block placed after E and before the long-epoch F block;
  `p99` entry removed. G runs for both conditions (rescore-only with cached banks).
- **Condition:block filter** — the night runner accepts `condition:block` arguments
  (e.g. `forate:G`) running only the entries of that labelled block for that condition;
  bare conditions keep working as today. A day run writes its own runs and summary like
  any night run.
- **Summary columns** — the night summary appends `score_pool`, `score_topk`,
  `score_toppct` from each run's config, next to the existing coreset/sigma columns.
- **Evaluation untouched** — threshold = quantile of val-good scores at the FPR target;
  AUROC/F1/recall work unchanged on any monotone pool scale. Thresholds are never compared
  across pools (different scales); runs are compared via AUROC/F1/recall.
- **Notebook untouched** — the analysis notebook reads runs and configs generically; new
  pool runs appear in index, leaderboard and heatmaps automatically. The good-tail
  outlier/overlap cells are the instrument for the success signal.

## Testing Decisions

- A good test checks external behavior only: map/config in, score out — never the internal
  chunking or softmax bookkeeping.
- **Seam 1 (existing, pure)**: `pool_score` with synthetic maps — `toppct` equals the
  mean of the top 1% pixels (AnomalyDINO `mean_top1p` definition); `topk100` dilutes a
  sub-k spike (10× spike over 25 px scores ~3× background, not 10×) while an extended
  defect keeps its level; `max` regression equals the stored-map max.
- **Seam 2 (existing, the scoring seam)**: `score_rows` against a small synthetic
  MemoryBank on CPU — a hot patch whose embedding is well-covered by the bank neighborhood
  scores strictly lower than the same patch distance un-reweighted (weight < 1); an
  isolated embedding passes through at full distance (weight ≈ 1); the returned map is
  identical across pools (pooling affects only the image score).
- Prior art: the scoring-seam spec established CPU testing of `score_rows` with synthetic
  tensors and a synthetic bank — the same pattern, no new seams.
- No GPU end-to-end tests: the day run (`forate:G`) is the real-data verification.

## Out of Scope

- Exposing `num_neighbors` of the reweighting as a config knob (fixed 9; revisit only if
  the pool wins).
- Generalized multi-NN scoring (k-NN distance averaging) in the global path.
- Any change to the bank recipe, bank file format, cache key, or bank fit paths.
- The tiled path's image score (already top-k over tiles).
- Reclassifying the noisy good images into borderline/gray, or any threshold/gonogo
  change — that decision is downstream of this sweep's evidence.
- Notebook redesign; the leaderboard label stays config-based.
- Full forate re-run: the day G-run plus tonight's non_forate run are the evidence set.

## Further Notes

- Reference implementations: anomalib PatchCore (`compute_anomaly_score`, num_neighbors=9,
  contextual reweighting of the hottest patch via its backbone embedding against the NN's
  support samples); patchcore-inspection by Amazon (image score = plain max of patch NN
  distances, no robust pooling); AnomalyDINO (`mean_top1p`, mean of the top 1% patch
  distances, its default image aggregation).
- Empirical motivation: two validation-good images (Pos209, Pos95) above threshold in 22/24
  night runs — systematic, not random noise; the good tail drives the threshold up and caps
  weak-class recall (bave ~0.07–0.09 everywhere).
- Success criterion: on the champion configs of both conditions, the robust pools drop the
  systematic good outliers below threshold without scrap-recall loss vs `max`; otherwise
  the noise is not punctual and the dirty-data/borderline route takes precedence.
- Commands after implementation: day verification `python night_run.py forate:G`
  (~20–30 min, cached banks); tonight `python night_run.py non_forate` (completes the
  skipped D block and includes G for both conditions).
- Config.json files of new runs serialize the full poc dict, so pool columns flow into the
  summary automatically; old runs lack the keys and are fine (fillna paths already in the
  notebook index).
