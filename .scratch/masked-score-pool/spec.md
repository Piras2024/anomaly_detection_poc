# Spec — Aggregazioni in-maschera (`masked_max` / `masked_toppct`) in `scoring.py`

Data: 2026-12-01 · Provenienza: analisi di graduazione notebook → libreria (sessione
2026-12-01, notebook `patchcore_regionale_forate_image_split_masked_only.ipynb` §2/§4).
I fatti citati — la duplicazione di `aggregate` in sei notebook e il drift già
accaduto tra i due gemelli masked_only — verificati sui sorgenti dei notebook.

Status: ready-for-agent

---

## Problem Statement

L'aggregazione in-maschera dello score immagine — `masked_max` (il massimo della
mappa dentro gli anelli, headline) e `masked_toppct` (la gemella in-maschera del
pool `toppct` della notte) col flag `valid_empty` — è definita in una funzione
`aggregate(cmap, m)` copiata in tutte e sei le generazioni di notebook. Le copie
sono già derivate: il gemello non_forate `_image_split_masked_only` calcola solo
`masked_toppct`, il forate anche `masked_max`, con lo stesso nome. L'aggregazione è
scoring, non narrazione: `scoring.py` possiede già il pooling globale (`pool_score`:
max / topk / toppct / reweight, col medesimo clamp `max(1, min(ceil(pct·n), n))`), ma
la variante in-maschera — l'aggregazione di fatto headline della generazione masked —
vive in kernel, senza test, e ogni generazione la riscrive.

## Solution

`scoring.py` ottiene la gemella in-maschera di `pool_score`, accanto all'originale:
una funzione pura che prende la mappa, la maschera di validità (il composito `anelli`
che il caller costruisce con `pixel_baseline.region_variant_mask`) e il `poc`, e
restituisce i punteggi delle varianti in-maschera con i fallback del notebook
promossi a contratto testato. I notebook importano e cancellano le copie. Le regole
semantiche del notebook diventano docstring normativa: niente max globale né
tassonomia argmax — la mappa fuori dagli anelli non ha significato rispetto a una
bank ad anello, quindi l'aggregazione è solo in-maschera, per qualunque policy di fit;
il fallback maschera vuota è conto alla mano (`valid_empty`), mai un numero che
sembri un punteggio in-maschera.

## User Stories

1. As a POC operator, I want the masked aggregations as a tested library function,
   so that `masked_max` and `masked_toppct` mean the same numbers in every
   notebook, table and future report.
2. As a maintainer of the scoring module, I want the masked pool beside
   `pool_score`, so that the clamp arithmetic (`ceil(score_toppct * n)`, clamp
   into [1, n]) is stated once for both the global and the masked pool.
3. As a POC operator, I want the empty-mask fallback as an explicit flag
   (`valid_empty`) in the returned dict, so that suspicious images surface in the
   audit print instead of silently producing whole-map numbers.
4. As a POC operator, I want the masked_toppct fallback to use the whole-map values
   and the masked_max fallback the map minimum, exactly as today, so that the
   historical notebook numbers stay reproducible after the move.
5. As an AFK agent implementing this, I want a pure array-level seam, so that I can
   test it CPU-only with synthetic maps and a synthetic poc.
6. As a maintainer of the notebook generations, I want the inline `aggregate`
   definitions deleted everywhere, so that the drift already observed between the
   two masked_only twins cannot recur.
7. As a reader of the §4 records loop, I want the rescore loop to call the library
   aggregation, so that the per-record dict assembly (`**aggregate(cmap, m)`)
   disappears from the notebooks.
8. As a future engineer, I want the docstring to state why the out-of-mask map is
   never aggregated (it means nothing against a ring bank), so that nobody
   "fixes" the max into a global one.
9. As a POC operator, I want `poc` read duck-typed on `score_toppct` only, so that
   the function works with any PocConfig-like carrier, the same contract as
   `pool_score`.
10. As a maintainer of the pixel-baseline geometry, I want the function to take the
    validity mask, not the geometry fractions, so that the library keeps owning the
    mechanism and the experiment keeps owning the values (`MASK_KW` stays a knob).

## Implementation Decisions

- **Seam (uno, nuovo, array-level)**: `scoring.masked_aggregations(cmap, valid,
  poc) -> dict`. `cmap` è la mappa smoothata (qualunque griglia quadrata: la mappa
  punteggiata a `input_size`), `valid` è la maschera booleana di aggregazione
  (stessa shape), `poc` supply `score_toppct`. Output: dict con chiavi esattamente
  `masked_max`, `masked_toppct`, `valid_empty`.
- **`masked_toppct`**: se `valid.any()`, i valori sono `cmap[valid]`; altrimenti
  `cmap.ravel()` (fallback whole-map del notebook). `k = max(1, min(int(np.ceil(
  poc.score_toppct * v.size)), v.size))` — lo stesso clamp di `pool_score` — e la
  media dei top-k via la stessa `_topk_mean` (nessuna copia dell'aritmetica).
- **`masked_max`**: `float(cmap[valid].max())` se `valid.any()`, altrimenti
  `float(cmap.min())` (fallback whole-map min).
- **`valid_empty`**: `not valid.any()` — un flag d'audit, non un punteggio.
- **`pool_score` resta intatto**: la funzione nuova è affiancata, non fusa; il pool
  globale continua a non sapere nulla delle maschere.
- **Equivalenza normativa documentata nel docstring**: a maschera piena
  (`valid` all-True) `masked_toppct` coincide con il pool `toppct` di
  `pool_score` — il test lo pina.
- **Chi costruisce la maschera resta caller-side**: i notebook continuano a fare
  `pixel_baseline.project_masks(...)` + `region_variant_mask(m, "anelli")` con i
  loro knob (`MASK_KW`, `POC.score_sigma`); la libreria non acquisisce alcuna
  costante di geometria.
- **Migrazione notebook**: le sei generazioni sostituiscono l'`aggregate` inline con
  `scoring.masked_aggregations` (spread nel record: `**scoring.masked_aggregations(
  cmap, valid, POC)`); la nota conta `valid_empty` dalla chiave del dict, come
  oggi. Gli assert anti-kernel-stantio sulle colonne di `scores` vengono rimossi.

## Testing Decisions

- Un buon test verifica comportamento esterno, mai interni: mappe sintetiche
  (valori noti, es. arange / costanti) e maschere sintetiche, un poc finto con solo
  `score_toppct`, nessun file, nessuna GPU, nessun forward.
- Prior art: `tests/test_score_pooling.py` (lo stile del pooling: stesse mappe
  sintetiche, stessi assert aritmetici), `tests/test_prep_fit_score_seam.py` per il
  duck-typing del poc.
- Casi coperti: toppct in-maschera = media dei top-ceil(pct·n) valori in-maschera
  (aritmetica esatta su mappe giocattolo); clamp a k ∈ [1, n] (maschera con un solo
  pixel; pct che sfora); fallback empty-mask per entrambe le varianti (toppct →
  whole-map values, max → min mappa) con `valid_empty` True; `valid_empty` False
  quando la maschera è viva; equivalenza masked_toppct/`pool_score("toppct")` a
  maschera piena; masked_max = max in-maschera esatto; dtype/shape arbitrarie della
  mappa (quadrata, qualunque lato).

## Out of Scope

- Il pooling globale `pool_score`: nessuna firma, nessun comportamento cambia.
- La proiezione delle maschere (`project_masks`, `region_variant_mask`): già in
  libreria, resta chiamata dal notebook.
- La variante della griglia patch per il fit (`patch_grid_mask`) e lo stream masked:
  territorio della spec `masked-fit-seam`.
- Le figure (distribuzioni, overlay): spec `masked-region-plots`.
- L'eventuale terza aggregazione (quantili in-maschera, argmax-taxonomy): solo
  menzionata nei commenti storici, non specificata.

## Further Notes

- Il drift `masked_max` (presente nel forate masked_only, assente nel non_forate) è
  l'evidenza che la copia non regge: dopo la migrazione la differenza tra gemelli
  sarà un knob dichiarato, non un'omissione silenziosa.
- La scelta del nome `masked_aggregations` (e non `aggregate`) evita l'ombra dei
  nomi nei kernel e dichiara il contratto: un dict di varianti, non un punteggio
  unico — l'headline (`masked_max`) resta una decisione di lettura del notebook.
- Glossario: `anelli` è il composito del GLOSSARY.md; la maschera `valid` passata
  alla funzione È quel composito — il docstring lo dice, la funzione non ricomponde
  mai i ring da sola.
