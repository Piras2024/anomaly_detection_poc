# Spec — Dataset merged forate + non_forate con soglia F1-max

Data: 2026-11-27 · Provenienza: grilling 2026-11-27 (due round di frontiera, tutti i
ramo confermati dall'utente; correzione aritmetica 413→397 documentata in Further Notes)
Status: ready-for-agent

---

## Problem Statement

Il POC tratta forate e non_forate come due studi separati: due bank, due soglie, due
metriche. Non sappiamo se una singola bank — addestrata sulle good di entrambe le
condizioni — regge la produzione con una sola soglia, né quanto la soglia attuale sia
fragile perché calibrata sulla val-good di un solo batch di produzione (forate: un solo
tray in val). Inoltre la soglia è oggi un quantile di FPR su good: non riflette il
compromesso precision/recall che interessa a chi deve decidere il go/no-go.

## Solution

Un esperimento merged a livello di Manifest (nessun file spostato): una pseudo-condizione
`merged` che unisce i due studi con regole di split nuove — good assegnate a tray interi
con val multi-tray esplicito, scarti trattati come anomalie generiche divise 50/50 tra val
e test in modo stratificato — punteggiata da una bank PatchCore sequenziale ad alta
risoluzione (layer1+layer2, stride 4) e valutata con una Operating threshold F1-max
calibrata su val (good come negativi, anomalie generiche come positivi). Il go/no-go
confronta per condizione FPR e recall generica contro i baseline per-condizione
ricalibrati con la stessa regola. Se il merged regge, un solo modello serve la linea;
se non regge, si tengono due modelli (e resta documentato perché).

## User Stories

1. As a POC operator, I want a merged pseudo-condition built in memory from the existing
   Manifest, so that I can test a single-bank model without duplicating or moving any
   image file.
2. As a POC operator, I want the merged val-good selected by explicit tray names
   (documented, seed-independent), so that the FPR estimate spans multiple production
   batches and is reproducible without a seed lottery.
3. As a POC operator, I want no tray to straddle train and val among good images, so
   that near-duplicate frames of the same shooting session never leak between the bank
   and the calibration set.
4. As a POC operator, I want all in-POC scraps split per-image 50/50 between val and
   test, stratified by condition and defect tag with a fixed seed, so that both sets
   keep a proportional mix of defect families and the test keeps enough anomalies.
5. As a POC operator, I want tray boundaries to apply only to good images, so that
   anomalies can straddle val/test without contaminating the bank (which never sees
   scraps).
6. As a POC operator, I want every anomaly treated as one generic class (no per-defect
   metrics), so that the merged experiment answers the production question: good vs
   anything-abnormal.
7. As a POC operator, I want the stratification to still use the original defect tags,
   so that the generic split keeps bave/ammaccatura/graffio/untagged represented
   proportionally in both val and test.
8. As a POC operator, I want gray-zone images to stay in their own bucket, excluded
   from the F1 calibration and reported separately, so that doubtful tags cannot bend
   the threshold.
9. As a POC operator, I want frame-clipped good images excluded from the merged
   train-good, so that the bank recipe keeps the study's prep-time rule unchanged.
10. As a POC operator, I want the merged bank fit with the sequential coreset at high
    patch resolution (layer1+layer2, stride 4), so that fine defect textures survive
    the coreset selection.
11. As a POC operator, I want the merged config as a normal design entry in a notebook
    (input 1024, coreset 4096, 10 epochs, tiling off), so that I can run it like any
    other experiment and get the same artifacts.
12. As a POC operator, I want a commented second design entry at native resolution
    (input 1696), so that I can verify the max-resolution hypothesis only if the first
    run promises.
13. As a POC operator, I want the bank cache to treat the merged run as its own recipe
    (config + 973/989 train files), so that merged banks never collide with the
    per-condition banks.
14. As a POC operator, I want the operating threshold chosen by maximizing F1 on the
    validation pool (val-good as negatives, val anomalies as positives), so that the
    threshold reflects the precision/recall trade-off instead of a raw FPR quantile.
15. As a POC operator, I want the baseline per-condition runs recalibrated with the same
    F1-max rule and generic anomalies from their existing scores files, so that the
    comparison is apples-to-apples without re-running anything.
16. As a POC operator, I want the go/no-go gate evaluated per condition (FPR and generic
    recall vs the per-condition baseline), so that a degradation hidden in the pooled
    average cannot pass unnoticed.
17. As a POC operator, I want an explicit success criterion (AUROC within ~0.02 of the
    best per-condition model, FPR and recall not worse per condition), so that the
    decision "one model or two" is data-driven, not aesthetic.
18. As a POC operator, I want score distributions, recall/FPR curves and the heatmap
    contact sheet for the merged run, so that I can eyeball where the single bank
    struggles per condition.
19. As a POC operator, I want the gray-zone report against the merged threshold, so that
    the doubtful images get the same audit treatment as in the per-condition studies.
20. As a POC operator, I want the merged split builder to assert the expected bucket
    counts, so that a routing mistake fails loudly instead of silently skewing metrics.
21. As a maintainer, I want the runner and night pipeline untouched, so that the merged
    experiment cannot regress the existing study behavior.
22. As a maintainer, I want the split extension to be backward compatible (scraps
    without an explicit val mark keep flowing to test), so that all existing manifests
    and runs keep their semantics bit-for-bit.
23. As a maintainer, I want the new threshold logic as a pure, import-safe function, so
    that it is testable without GPU, files or notebooks.
24. As an AFK agent, I want the notebook to fail with a loud assert when bucket counts
    deviate from the spec, so that I cannot silently produce a skewed experiment.
25. As a QA reviewer, I want the merged run artifacts in the standard runs directory
    (scores, metrics, contact sheet), so that the existing audit tooling reads them
    without adaptation.

## Implementation Decisions

- **Veicolo**: nuovo notebook `run_merged_experiment.ipynb`, interface-only come
  `run_experiments` (knobs nella cella, logica nei moduli flat). Il runner e la pipeline
  notturna restano intoccati.
- **Merged Manifest builder** (funzione pura nel modulo che possiede Manifest e
  selezione bucket): prende il Manifest framing-augmentato, copia le righe in-POC di
  entrambe le condizioni con condizione `merged`, e riscrive i campi split:
  - val-good per tray espliciti — forate: AR230524155335 + AR230505145703 (263 good);
    non_forate: AR230524155335, AR230613095134, AR231025104259, AR231025122859 +
    AR230524153008 come quinto tray (397 good); tutte le altre good vanno a train
    (frame-clipped esclusi dal train, regola prep-time invariata)
  - scarti: split per-immagine 50/50 tra val e test, stratificato per condizione × tag
    di difetto, seed 42, campionamento deterministico (groupby + sample con random
    state); i tag restano nella colonna difetto per la stratificazione ma le metriche
    li ignorano (anomalia generica)
  - borderline → bucket gray-zone, invariato
- **Estensione della selezione bucket** (unica modifica a un seam esistente,
  backward-compatible): oggi l'instradamento manda ogni scarto nel bucket test a
  prescindere dalla colonna split; dopo l'estensione, uno scarto marcato `split=val`
  finisce nel bucket val, il default resta test. I manifest esistenti (scarti già
  marcati test) producono gli stessi bucket di prima.
- **Config merged**: PocConfig con coreset sequenziale (4096, 10 epoche); design entry
  `merged_seq1024` — input 1024, layer1+layer2 (stride 4), crop on, rotation off,
  tiling off; seconda entry `merged_seq1696` commentata, da scommentare solo se la
  prima promette. La chiave cache della bank (bank recipe = prep-time rule + parametri
  di fit + file di train) rende la bank merged automaticamente distinta.
- **Operating threshold F1-max**: nuova funzione pura di valutazione che prende i punteggi
  negativi (val-good) e positivi (val-anomaly) e restituisce la soglia che massimizza la
  F1 sulla stessa griglia di candidati usata dalle metriche di run (quantili 1–99%).
  La `evaluate_run` esistente e la sua `f1_max` (calcolata su val-good + scarti del run)
  restano intoccate: il notebook merged non usa quel percorso.
- **Gate per condizione**: baseline = run c6 (forate) e c4notiled (non_forate),
  ricalibrati con la stessa regola F1-max e ricalcolati con anomalie generiche dai loro
  scores esistenti (niente rerun). Gate: FPR e recall generica per condizione non peggiori
  del baseline. Successo: AUROC merged entro ~0.02 dal migliore per-condizione; fallimento
  → si tengono due modelli separati (il piano B — quote 50/50 di patch per condizione nel
  coreset — è fuori scope, e matematicamente equivale a due bank con distanza min).
- **Zero fisica**: nessuna immagine copiata, nessun cambio a `prepare_dataset` o all'albero
  `dataset/`; il merged vive solo in memoria nel notebook.

## Testing Decisions

- Si testa solo comportamento esterno: bucket in ingresso → bucket in uscita, punteggi →
  soglia; mai dettagli interni.
- Selezione bucket merged: funzione pura DataFrame-in/DataFrame-out — conteggi attesi
  (train-good, val-good per condizione, val-anomaly ≈151, test ≈151, gray 41),
  determinismo al seed fisso, invariante no-straddle per le good, e backward compatibility
  (un manifest di studio esistente produce gli stessi bucket di prima della modifica).
  Prior art: test dell'ingresso Manifest e della selezione bucket già presenti in tests.
- Operating threshold F1-max: serie sintetiche di punteggi con F1 argmax noto (casi:
  separazione perfetta, overlap parziale,positivi/negativi sbilanciati, edge con zero
  positivi che deve fallire rumorosamente). Prior art: i test della soglia quantile/rank.
- Il runner non cambia → nessun nuovo test runner; il notebook è interface-only e non si
  testa (convenzione del repo).

## Out of Scope

- Piano B di ribilanciamento (quote 50/50 di patch per condizione nel coreset) — previsto
  solo come follow-up se i gate falliscono.
- Il run a risoluzione nativa 1696 (entry commentata, seconda fase).
- Leave-one-tray-out / k-fold per la varianza della FPR tra tray.
- Modifiche a prepare_dataset, all'albero dataset/, al runner, alla pipeline notturna, a
  plots (usa le figure esistenti).
- Metriche per famiglia di difetto sul merged (le anomalie sono generiche; il tag serve
  solo alla stratificazione).
- Aggiornamento del Glossario (regola F1-max nella definizione di Operating threshold) —
  da fare dopo l'esperimento, se la regola diventa canonica.

## Further Notes

- **Correzione 413→397**: in grilling la val non_forate era stata confermata come
  "4 tray attuali + AR231025104259 (51) → 413 good", ma AR231025104259 è già tra i 4 tray
  di val attuali (362 good). La composizione a 5 tray reale più vicina all'intento
  ("più tray in val") aggiunge AR230524153008 (35 good) → 397. Totale merged: train-good
  989, val-good 660, val-anomaly ≈151, test ≈151, gray 41.
- Perché lo straddle di tray è ammesso per gli scarti e vietato per le good: la bank vede
  solo good; le good dello stesso tray sono quasi-duplicati (stessa sessione, stesso
  batch) e il leak train→val gonfierebbe l'FPR. Gli scarti non entrano mai nella bank,
  quindi il loro straddle val/test non contamina il modello; il rischio residuo (soglia
  calibrata su anomalie facili dello stesso tray) è mitigato dalla stratificazione.
- Equivalenza documentata in grilling: bank unica con quote 50/50 per condizione sul
  coreset ≡ due bank con distanza min. Il piano A (bank unica senza quote) è quello in
  spec; l'equivalenza è la ragione per cui il piano B non è "ancora una bank".
- Contesto numerico di partenza (in-POC): forate train 473 / val 213 / test 177 (bave 91,
  ammaccatura 59, graffio 27) / gray 17; non_forate train 601 / val 362 / test 125
  (untagged 100, ammaccatura 18, graffio 6, bave 1) / gray 24.
