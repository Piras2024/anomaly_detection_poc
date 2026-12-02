# Spec — Metriche operative e selettori FP/FN in `evaluation.py`

Data: 2026-12-01 · Provenienza: analisi di graduazione notebook → libreria (sessione
2026-12-01, notebook `patchcore_regionale_forate_image_split_masked_only.ipynb` §5/§7).
I fatti citati — le definizioni duplicate in tutte le generazioni di notebook, la
convenzione F1=0 a zero allarmi, gli arrotondamenti a 3 decimali — verificati sui
sorgenti dei notebook e su `evaluation.py`.

Status: ready-for-agent

---

## Problem Statement

Le metriche del punto operativo (Operating threshold) vivono nei kernel dei notebook:
`gen_metrics` (recall su tutto lo scrap, precisione e F1 alla soglia), `f1_family` (F1
della famiglia good-vs-difetto alla soglia), la derivazione della colonna `group`
(scrap → difetto, val → good(val), altro → gray) e la selezione dei falsi positivi e
dei falsi negativi per gli overlay. Sono copiate identiche in tutte e sei le
generazioni di notebook alla root (`patchcore_regionale_forate.ipynb`,
`patchcore_regionale_non-forate.ipynb`, i due gemelli `_image_split`, i due
`_image_split_masked_only`): ogni correzione o estensione va replicata a mano in sei
celle, senza test, con il rischio di drift già visto per `aggregate` (il gemello
non_forate masked_only ha perso `masked_max` rispetto al forate). Nel frattempo
`evaluation.py` possiede già le regole di soglia (quantile/rank), `evaluate_run`,
la curva F1 e i verdetto go/no-go: le metriche del punto operativo sono il pezzo
che manca, e sono pure, CPU-only e perfettamente testabili.

## Solution

Le quattro funzioni Entrano in `evaluation.py` come funzioni pure sugli array /
sul frame degli score, accanto a `threshold` ed `evaluate_run`, con le stesse
convenzioni di arrotondamento dei dict di metriche. I notebook le importano e
cancellano le definizioni inline: la definizione vive in un solo modulo, coperta da
test CPU, e le celle di difesa dal kernel stantio ("l'`aggregate`/`gen_metrics` in
kernel è vecchia — riesegui §…") diventano inutili. Nessun nuovo seam: il più alto
esistente è `evaluation.py` stesso, ed è dove ogni regola di lettura del POC già vive.

## User Stories

1. As a POC operator, I want `gen_metrics` as a tested library function, so that the
   operating-point metrics (rec_scrap, prec, f1) mean the same thing in every
   notebook and report I read.
2. As a POC operator, I want the zero-alarm convention encoded in one place (F1 = 0,
   never NaN), so that an empty pool never shows up as a silent NaN in my tables.
3. As a POC operator, I want `f1_family` in the library, so that the per-family
   tables and the per-family distribution panels compute the same F1.
4. As a POC operator, I want the good(val) / gray / defect group labeling as a
   library helper, so that every section that slices by group uses the same
   vocabulary and the same mapping.
5. As a POC operator, I want FP/FN selection as library helpers, so that the overlay
   sections pick exactly the images the metrics flagged, in the same order the
   reading expects (FP: val-good above threshold, descending; FN: test scrap below
   threshold, ascending from the most severe miss).
6. As a maintainer of the evaluation module, I want the metric helpers next to
   `threshold` and `evaluate_run`, so that rounding conventions and pool definitions
   stay in one module instead of six kernels.
7. As an AFK agent implementing this, I want pure array-level functions, so that I
   can test them CPU-only with synthetic score arrays and no fixture files.
8. As a maintainer of the notebook generations, I want the inline definitions
   deleted after the import switch, so that no second definition can drift again.
9. As a reader of the metrics tables, I want the same rounding (3 decimals) the run
   metrics use, so that notebook tables and metrics.json are directly comparable.
10. As a future engineer, I want the helper docstrings to state the pooled-negative
    convention (validation-good as negatives), so that the good-vs-anything
    semantics are unambiguous at the definition site.
11. As a POC operator, I want the helpers to be agnostic of the scores frame's
    provenance (night run, in-memory notebook bank, merged run), so that I can reuse
    them on any frame carrying bucket/subset/defect/score.
12. As a maintainer of the go/no-go study, I want these helpers to stay strictly
    read-side (no verdict logic), so that the operator's eyeball reading remains the
    only acceptance decision, per the specs that introduced the tables.

## Implementation Decisions

- **Seam (una sola, esistente)**: `evaluation.py`. Nessun nuovo modulo, nessun
  cambio a `runner.py`, `scoring.py`, `pixel_baseline.py`.
- **`operating_metrics(scrap_scores, val_scores, threshold) -> dict`**: twin array-level
  di `gen_metrics`. Input: gli score (o Series) di tutto lo scrap e i val-good.
  Output: `{"rec_scrap", "prec", "f1"}` arrotondati a 3. Convenzioni del notebook,
  ora normative: recall su TUTTO lo scrap (famiglie insieme, untagged incluso);
  `prec = tp / (tp + fp)` con fp = val-good sopra soglia; `rec = NaN` su scrap
  vuoto; `f1 = 0.0` (mai NaN) quando tp = 0 o tp + fp = 0.
- **`family_f1(defect_scores, val_scores, threshold) -> float`**: twin di `f1_family`;
  fp comuni a tutte le famiglie (gli stessi val-good sopra soglia), tp = difetti
  della famiglia sopra soglia; F1 = 0.0 alla stessa convenzione; arrotondato a 3.
- **`group_labels(res) -> pd.Series`**: la derivazione della colonna `group`
  (subset == "scrap" → `defect`; altrimenti bucket == "val" → `good(val)`;
  altrimenti `gray`), allineata all'indice del frame. I notebook rimpiazzano il
  doppio `np.where` con `res["group"] = evaluation.group_labels(scores)`.
- **`false_positives(res, score, threshold)` / `false_negatives(res, score,
  threshold)`**: i selettori degli overlay. FP: righe (bucket == "val") &
  (subset == "good") con score ≥ soglia, ordinate per score decrescente. FN: righe
  (bucket == "test") & (subset == "scrap") con score < soglia, ordinate per score
  crescente (la mancata più grave per prima). `score` è il nome della colonna
  variante (`masked_max`, …) — i selettori non sanno nulla delle varianti.
- **Niente logiche di verdetto**: le funzioni misurano, non decidono (stesso
  confine di `evaluate_run` rispetto a `go_no_go`).
- **Import-safe**: nessun side effect a modulo caricato; nessun I/O.
- **Migrazione notebook**: tutte e sei le generazioni alla root sostituiscono le
  definizioni inline con gli import e cancellano le celle/funzioni duplicate; gli
  assert anti-kernel-stantio che difendevano la definizione in kernel vengono
  rimossi (autoreload + un solo punto di definizione li rendono morti).

## Testing Decisions

- Un buon test verifica comportamento esterno, mai interni: array sintetici di
  score, nessun file, nessuna GPU, nessun mock di frame interni. Le convenzioni
  (arrotondamenti, F1=0, NaN su pool vuoto, ordinamenti) sono il contratto
  osservabile.
- Prior art: `tests/test_f1_max_threshold.py` (stesso stile di convenzioni di
  arrotondamento e pool), `tests/test_evaluate_run_rule.py` (regole di soglia),
  `tests/test_acceptance_verdict.py` (verdetto fuori dal perimetro, metriche dentro).
- Casi coperti: rec_scrap include untagged; fp condivisi tra famiglie; f1 = 0.0 a
  zero allarmi o zero punti (mai NaN); rec NaN su scrap vuoto; arrotondamenti a 3;
  mapping dei group per ogni combinazione (bucket, subset) inclusi test-good (→
  gray) e gray bucket (→ gray); FP ordinati discendente con sola val-good; FN
  ordinati crescente con sola test-scrap; soglia applicata con la regola s ≥ t
  (reject at s >= t, la convenzione dello studio); indipendenza dall'ordine delle
  righe del frame in ingresso.

## Out of Scope

- Ogni modifica a `evaluate_run`, `go_no_go`, `threshold`, `f1max_threshold`: le
  funzioni nuove non rimpiazzano la pipeline dei run, affiancano i notebook.
- La migrazione delle figure (pannelli distribuzioni, overlay) e delle aggregazioni
  in-maschera: spec separate (`masked-region-plots`, `masked-score-pool`).
- La sostituzione della lettura a occhio con verdetto automatico sulle tabelle.
- La modifica dei notebook oltre allo switch delle definizioni: numeri, disegni e
  pre-registrazioni restano intatti.

## Further Notes

- Il drift osservato su `aggregate` (gemello non_forate masked_only senza
  `masked_max`) è la motivazione di fondo: le funzioni di lettura copiate in sei
  kernel derivano prima o poi. Le metriche sono il pezzo più a rischio perché
  ogni tabella §5 le consuma.
- La firma array-level (Series/array, non DataFrame di scrap) è voluta: il notebook
  passa `scrap[scrap.defect == d].score` già affettato a `f1_family`; la versione
  libreria mantiene quella forma, il frame resta caller-side.
- Glossario: Operating threshold, Gray-zone, validation-good sono i termini del
  GLOSSARY.md; i docstring li usano negli stessi sensi.
