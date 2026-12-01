# Spec — Gemello masked-fit forate con split random per immagine

Data: 2026-11-30 · Provenienza: grilling 2026-11-30 (tre round di frontiera, tutti i
rami confermati dall'utente; i fatti citati — 473/191 good forate, greedy-20% per tray
sforato al ~29%, dipendenze di §3 da §9/§10, glob degli assignment CSV — verificati sul
manifest, su `prepare_dataset.py`, `intake.py` e sul notebook template). I seam
(`resplit_good_per_image` in intake + assignment CSV) sono stati confermati
esplicitamente dall'utente durante il grilling.

**Re-pin 2026-11-30 (ticket 04, decisione operatore)**: la pass di riclassifica fp/fn,
quiesciuta nel pomeriggio, ha demozzo **solo good in val** — forate 686 → 664 good
(val 213 → 191, train 473 intatto), non_forate 963 → 926 (val 362 → 325, train 601
intatto); manifest e disco verificati coerenti (ogni rel_path risolve, nessun
duplicato). I numeri citati qui sotto sono aggiornati allo stato post-pass; gli
artifact di riferimento della notte restano nello stato pre-pass (686) — i confronti
attraversano anche questo cambio, oltre agli split.

Status: ready-for-agent

---

## Problem Statement

Il notebook masked-fit forate (`patchcore_regionale_forate.ipynb`) misura le sue
metriche su **un unico split**: le good in val sono i tray scelti dal greedy-20% per
**tray intero** a seed 42 del dataset prep (191 val-good, ~29% delle 664 good dopo il
re-pin post fp/fn pass — il greedy sfora per interezza di vasca), e le 473 train-good
che alimentano il bank masked condividono la vasca con le 191 good di val usate per
calibrare la soglia
operativa. Non sappiamo quanto dell'attuale punto operativo dipenda dal vincolo di
tray — cioè dalla correlazione fra immagini della stessa vasca — e quanto sia
rappresentativo di una randomizzazione pura a livello di immagine. Per saperlo serve
un gemello dell'esperimento in cui l'**unità di randomizzazione è l'immagine**, non la
vasca.

## Solution

Un secondo notebook, gemello del masked-fit forate, identico in knobs, disegni,
maschere, fit, rescoring, tabelle e overlay, con **una sola differenza sperimentale**:
lo split train/val delle good è ritirato a livello di immagine (i.i.d., nessun vincolo
di tray — immagini della stessa vasca possono finire una in train e una in val),
mantenendo le **size esatte di oggi** (473 train-good / 191 val-good) così che
l'unica variabile fra i due notebook sia il vincolo di tray rimosso. Le scrap restano
tutte in test come oggi, gray ed escluse passano through intatte. Il draw è seedato
(knob `SPLIT_SEED = 42`, un solo draw), la sua seam è una funzione pura in
`intake.py` gemella del resplit a tray, e l'assegnazione è salvata in un CSV di audit
dedicato. Il controllo di coerenza a metriche con il run della notte (§3 del template)
esce perché con pool di val diversi non può più coincidere; il confronto col run della
notte resta nelle tabelle e negli overlay, coperto da una riga di caveats in testata.
La lettura resta a occhio, dell'operatore.

## User Stories

1. As a POC operator, I want a twin of the masked-fit forate notebook whose good
   train/val split is drawn per image instead of per tray, so that I can measure how
   much the tray constraint shapes the operating point.
2. As a POC operator, I want the random draw to keep today's exact sizes (473
   train-good / 191 val-good), so that any metric difference against the twin comes
   from the assignment, not from pool sizes or quantile granularity.
3. As a POC operator, I want images of the same tray to be allowed to straddle train
   and val, so that the experiment isolates the tray-correlation effect — the very
   invariant the original protocol enforces is the hypothesis under test.
4. As a POC operator, I want all scrap images to stay in test exactly as today, so
   that the anomaly pool the metrics score is unchanged.
5. As a POC operator, I want the Gray-zone and excluded rows to pass through
   untouched, so that the draw changes nothing else about the row selection.
6. As a POC operator, I want the draw seeded via a knob (`SPLIT_SEED`), so that the
   experiment is reproducible and re-runnable at another draw without editing code.
7. As a POC operator, I want exactly one draw at `SPLIT_SEED = 42`, so that this stays
   a twin experiment rather than a variance study.
8. As a POC operator, I want the seed knob kept separate from the global
   `runner.set_seed(42)`, so that the split draw cannot silently shift fit
   determinism.
9. As a POC operator, I want the per-image assignment saved to an audit CSV, so that
   every number in the notebook is traceable to an explicit rel_path → split file.
10. As a maintainer of the split-consistency study, I want the audit CSV to not match
    the `split_assignments_seed*.csv` glob, so that the split-consistency audit (which
    validates every such file against its own greedy draws) cannot break.
11. As a POC operator, I want the masked banks refitted on the new train-good
    composition, so that the bank sees a per-image-random training set.
12. As a POC operator, I want the Operating threshold still calibrated at the 5% FPR
    quantile on the new val-good pool, so that the reading rules stay the study's
    official ones.
13. As a POC operator, I want the night bank and its reference run still loaded and
    used by the comparison sections, so that the pre-registered comparisons survive
    (with an explicit caveat).
14. As a POC operator, I want the metric-level coherence check against the night run
    dropped, so that the notebook never presents a cross-split metric comparison as a
    coherence check.
15. As a POC operator, I want one caveats line in the header stating that comparisons
    against the night run cross different splits, so that no reader mistakes the
    difference for method effect alone.
16. As a POC operator, I want the header's description of the night bank's role
    updated (it no longer serves a coherence section), so that the document matches
    what the code does.
17. As a POC operator, I want the sections renumbered with all textual references
    updated, so that the twin notebook reads cleanly without a numbering gap.
18. As a POC operator, I want the notebook to start with cleared outputs, so that the
    rerun is the evidence and the file stays light.
19. As a POC operator, I want the same loud-assert discipline as the tray resplit
    (row counts, good counts, only-good-rows-changed), so that a broken draw fails
    loudly instead of silently producing wrong numbers.
20. As an AFK agent implementing this, I want the split seam as a pure, deterministic
    function in `intake.py`, so that I can test it CPU-only without touching the
    dataset tree.
21. As an AFK agent implementing this, I want the notebook to derive the val fraction
    from the on-disk good split, so that the sizes stay pinned to today's without a
    hard-coded count going stale.
22. As a maintainer, I want the write side of the dataset untouched
    (`prepare_dataset.py` frozen), so that the on-disk split and every existing run
    keep their meaning.
23. As a POC operator, I want the new notebook to write nothing to `poc_output/`
    beyond the framing cache and the assignment CSV, so that the artifact space stays
    as quiet as the template's.
24. As a future engineer, I want the glossary's Resplit entry to stay tray-scoped and
    the per-image draw described on its own terms, so that the two split designs are
    not conflated.

## Implementation Decisions

- **Seam (una sola, nuova)**: `intake.resplit_good_per_image(manifest, condition,
  seed, val_frac)` — gemella per-immagine di `resplit_good_by_tray`. Puramente
  deterministica da (rows, seed, val_frac): no I/O, no globali, il manifest di input
  mai mutato; ritorna una copia completa con la colonna `split` riscritta **solo**
  sulle good in-POC della condizione con split in (train, val). Il draw: permutazione
  seedata delle righe good, val = prime `round(n_good * val_frac)`. Le good
  frame-clipped partecipano al conteggio e al draw esattamente come prep le contava
  (la convenzione del resplit a tray; per forate il conteggio è zero). Loud asserts in
  stile merged-builder: conteggio righe conservato, conteggio good per condizione
  pinnato, nessun valore di split cambiato fuori dalle good della condizione, val-good
  ≥ guardia minima (la soglia quantile 5% degenera sotto di essa).
- **val_frac derivato, non hardcoded**: il notebook calcola
  `val_frac = n_val_good_on_disk / n_good_on_disk` per la condizione dal manifest
  caricato (al re-pin 2026-11-30: 191/664 ≈ 0.2877) e lo passa alla seam — le size
  restano pinnate a quelle del corrente split su disco senza costanti che invecchiano.
- **Knob**: `SPLIT_SEED = 42` nella cella Knobs del nuovo notebook, distinta da
  `runner.set_seed(42)` (che resta il seed globale di determinismo). Un solo draw.
- **Audit**: `poc_output/split_assignments_image_seed{SPLIT_SEED}.csv`
  (rel_path → split, righe della condizione). Il suffisso `image_` è voluto: il glob
  `split_assignments_seed*.csv` è letto dall'audit di `split_consistency.ipynb`, che
  valida ogni file contro i **suoi** draw greedy e fallirebbe su un assignment
  per-immagine.
- **Punto di innesto unico**: nel notebook il manifest viene sovrascritto con il draw
  subito dopo `framing.ensure` e **prima** di `intake.split_rows` — tutto il resto del
  notebook (buckets, fit, rescore, metriche, overlay) legge la selezione dallo split
  sovrascritto senza altro cambiamento.
- **Bank e cache**: nessun `run_design`, nessun file di bank in `poc_output/`: i bank
  masked restano in memoria (fit sui nuovi `buckets["train"]`, stessa ricetta della
  notte — la Bank recipe non cambia, cambia la composizione del training set). Il bank
  della notte e il run di riferimento restano pin-nati per nome in §1 per le sezioni di
  confronto.
- **§3 scartata**: il controllo di coerenza a metriche (threshold/auroc/recall vs run
  di riferimento) non può più coincidere con pool di val diversi — gli score
  per-immagine del bank della notte non dipendono dal bucket, le metriche sì. La cella
  e il suo markdown escono; `full_res` non ha altri consumatori. Il caricamento di
  bank + run di riferimento resta in §1: lo usano le sezioni di confronto e overlay.
- **Rinumerazione**: §4→3, §5→4, §6→5, §7→6, §8→7, §9→8, §10→9, con tutti i
  riferimenti testuali aggiornati ("tabella §6"→§5 nelle nuove §6/§7, "della §8"→§7
  nella nuova §8, "ricalibrata a p95 in §6"/"da §6"→§5 nella nuova §9, "overlay (sez.
  9) e confound (sez. 8)"→"sez. 8 / sez. 7" nella cella Knobs, "riparti dalla cella
  10a"→9a, "stesso blocco a 4 pannelli di §8"→§7).
- **Testata**: aggiornata la frase sul ruolo del bank della notte (non più "solo al
  controllo di coerenza di §3": serve alle sezioni di overlay/rescore-only); aggiunta
  una riga di caveats ("i confronti vs la notte attraversano split diversi: la
  differenza include l'effetto split, non solo il metodo"); aggiornata la nota sulle
  scritture (framing cache + assignment CSV).
- **Notebook nuovo** alla root del repo, stile dei notebook esistenti (import dai
  moduli flat, knob in testa), nome `patchcore_regionale_forate_image_split.ipynb`,
  outputs azzerati.
- Tutto il resto identico al template: DESIGNS (`c6var0`), PocConfig (crop_margin_px
  120, coreset 8192, pool `toppct`), MASK_KW, CORESET_SIZES (8192/2048), aggregazioni
  (`masked_max` headline, `masked_toppct` secondaria), regole di soglia (quantile +
  rank), tabelle §5/§9 (nuova numerazione) con Δ vs baseline, distribuzioni, listing
  FP/FN e overlay.

## Testing Decisions

- Un buon test verifica comportamento esterno, mai interni: DataFrame sintetici
  CPU-only (nessun file, nessuna GPU) attraversano il seam della funzione pura e
  verificano il contratto dei bucket attraverso `intake.split_rows` — la stessa
  selezione che il notebook consumerà.
- Prior art: `tests/test_split_resplit.py` (il gemello diretto — stessi assert,
  stesso stile, unità di randomizzazione diversa), `tests/test_merged_builder.py`
  (replica sintetica spec-shaped, loud assert di determinismo/invarianti/conteggi),
  `tests/test_intake_val_scrap.py` e `tests/test_intake_gray_split.py` per lo stile
  degli intake test.
- Casi coperti per la nuova funzione: determinismo (stesso seed → stesso split),
  unità per-immagine (righe dello stesso tray possono finire su lati opposti —
  l'invarianza rotta è la feature), conservazione delle size (a val_frac pari al
  rapporto on-disk: 473/191), nessuna scrap in val, gray ed escluse intatte,
  conteggio righe e colonne conservato, solo good della condizione cambiate, guardia
  val-good minima (violazione → errore esplicito), indipendenza dall'ordine delle
  righe del manifest in input.
- Verifica di esecuzione end-to-end: è la corsa vera — il notebook nuovo è
  l'evidenza (nessun test GPU); il fit masked in memoria costa circa un quarto di un
  fit notturno full per taglia.

## Out of Scope

- Il gemello non_forate (`patchcore_regionale_non-forate`): solo forate, come il
  template indicato.
- Studio di varianza a più seed: un solo draw a `SPLIT_SEED = 42` (la varianza fra
  draw è territory dello studio a tray in `split_consistency.ipynb`).
- Qualunque modifica a `prepare_dataset.py`, al dataset tree su disco, al manifest
  su disco: il draw vive in memoria e nel CSV di assignment.
- Qualunque modifica a `runner.py`, `evaluation.py`, `patchcore.py`, `scoring.py`,
  `pixel_baseline.py`: la spec tocca solo `intake.py` (nuova funzione), i test e il
  notebook nuovo.
- Logiche di verdetto/go-no-go sulle tabelle: la lettura è a occhio.
- Modifiche a `split_consistency.ipynb` e al suo audit: l'unico vincolo è la non
  collisione del glob.
- La pseudo-condizione merged e ogni confronto col suo verdetto.
- Confronti numerici 1:1 fra i due notebook come verdetto automatico: la lettura
  cross-split resta all'operatore, con il caveats in testata.

## Further Notes

- **Perché le size identiche**: il greedy-20% per tray realizza ~29% di val-good
  (191/664 al re-pin) per lo sforo di interezza vasca. Mantenere le stesse size isola l'unità
  di randomizzazione: n train-good, n val-good e granularità del quantile p95 restano
  identici fra i gemelli, quindi ogni differenza di metriche è assegnazione, non
  pool.
- **Leakage attesa e voluta**: con il vincolo di tray rimosso, immagini della stessa
  vasca finiscono sia nel bank sia in val-good: la stima di FPR su val-good diventa
  ottimista di proposito rispetto al regime tray-intatto. È esattamente l'effetto che
  l'esperimento vuole misurare — confrontata con il gemello, la differenza quantifica
  il valore del vincolo di vasca.
- **Il seed di fit resta inerte**: come da blocco R (c6var0/1/2, metriche identiche
  alla quarta decimale), con augmentation none il bank è funzione pura della lista di
  training e della ricetta. La variazione fra i due notebook viene tutta dalla
  composizione train/val dei good e dalla ricalibrazione della soglia.
- **Glossario**: la voce **Resplit** resta scoped ai tray ("never a new split
  design"); il draw per-immagine è di proposito un **nuovo disegno di split** — se il
  risultato verrà adottato, merita una voce propria (candidato: "Image draw" /
  per-image resplit) invece di allargare quella esistente.
- **Sui numeri citati**: 473/191 (re-pin post fp/fn pass 2026-11-30; era 473/213) e
  le per-famiglia (bave 91, ammaccatura 59, graffio 27 — invariate dalla pass) sono i
  conteggi forate on-disk, verificati sul manifest; l'audit CSV e
  i loud assert della seam li re-verificano a ogni esecuzione.
