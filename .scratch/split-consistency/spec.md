# Spec — Consistenza delle top run: risplit a tray + seed 1–3

Data: 2026-11-30 · Provenienza: grilling 2026-11-30 (tre round di frontiera, tutti i
rami confermati dall'utente; i fatti citati — inerzia del seed di fit, assenza di scrap
in val, struttura a tray — verificati sul manifest e nei moduli)
Status: ready-for-agent

---

## Problem Statement

La leaderboard notturna indica due run vincitrici — forate c6 (768, layer1+2,
sequential 8192×5) con AUROC 0.9603 alla vista toppct e non_forate c4g1696 (1696,
layer2+3, sequential 8192×5) con AUROC 0.9455 alla vista max — ma i loro numeri sono
misurati su **un unico split**: le good in val sono tray specifici (forate: il solo
tray AR230524155335, 213 good; non_forate: 4 tray, 362 good) scelti dal greedy a seed
42 del dataset prep. Non sappiamo se le top run siano buone perché buone o perché
fortunate col loro split: la soglia operativa è calibrata su una val-good piccola e
mono-sessione, e il bank vede solo i tray rimasti. In più non possiamo "riallenate
con seed variabili" nel senso ingenuo: con augmentation none il fit è deterministico
(il blocco R c6var0/1/2 ha prodotto metriche identiche alla quarta decimale), quindi
il seed del fit non è una sorgente di variazione — l'unica randomizzazione reale è la
composizione dello split.

## Solution

Un esperimento di consistenza a split variabile, senza toccare il dataset tree né il
protocollo di studio. Per ogni condizione si ridisegna lo split dei soli good
rimescolando **tray interi** fra train e val con lo stesso greedy 20% del protocollo
originale, a seed 1, 2, 3 (il 42 resta l'ancoraggio storico); gli scrap restano tutti
in test (identici fra seed, mai in val), gray ed esclusione frame-clipped intoccati.
Per ogni seed si riallena la bank della top config di condizione e si riscora con la
sua vista di scoring (c6 → toppct, c4g1696 → max), con soglia operativa al **5% FPR**
(regola quantile). Il risultato è una tabella unica — niente logiche di verdetto —
con per ogni riga: seed, soglia, FPR realizzato, AUROC, F1-max, recall e precision
generali, n train-good, n val-good, recall per famiglia e latenza; accanto ai seed
nuovi anche le righe di ancoraggio a split originale, ricalcolate al 5% con la stessa
regola dai scores.csv storici. La lettura di consistenza è a occhio, dell'operatore.

## User Stories

1. As a POC operator, I want the two top configs re-fitted on three re-drawn tray
   splits each, so that I can see whether their headline metrics survive resampling.
2. As a POC operator, I want the reshuffle to move whole trays between train and val,
   so that the study's "one tray never straddles train/validation" invariant holds in
   every repeat.
3. As a POC operator, I want the reshuffle to reuse the original greedy-20% protocol
   with a different seed only, so that the new splits are re-draws of the same
   protocol rather than a new split design.
4. As a POC operator, I want no scrap images in validation under any seed, so that
   the val-good pool stays a pure good calibration set as today.
5. As a POC operator, I want the scrap test set identical across seeds, so that
   metric differences between seeds come from bank composition and threshold
   calibration only.
6. As a POC operator, I want the gray bucket and the frame-clipped exclusion left
   untouched, so that the resplit changes nothing else about the study's row
   selection.
7. As a POC operator, I want each repeat scored with the config's own headline view
   (toppct for c6, max for c4g1696), so that the table compares each config at the
   operating point that made it the leader.
8. As a POC operator, I want the operating threshold set at 5% FPR with the quantile
   rule, so that the table is readable on the same alarm-permissiveness scale as the
   5% leaderboard I already use.
9. As a POC operator, I want realized FPR and threshold shown next to each row, so
   that I can judge how faithfully the 5% target was met on small val-good pools.
10. As a POC operator, I want generic (all-scrap) recall and precision per run, so
    that I can read the good-vs-anything trade-off without summing families by hand.
11. As a POC operator, I want the original split (seed 42) as anchor rows recomputed
    at 5% from the historical scores, so that old and new runs sit in one comparable
    table.
12. As a POC operator, I want n train-good and n val-good per row, so that I can spot
    seeds whose val is too thin to trust (e.g. the 50-image tray entering val).
13. As a POC operator, I want per-family recall columns kept in the table, so that a
    family-level drop behind an aggregate stability is visible.
14. As a POC operator, I want no pass/fail verdict logic anywhere, so that the
    consistency judgment stays mine.
15. As a POC operator, I want the split assignment of every seed saved to disk, so
    that any repeat can be audited or replayed later.
16. As a POC operator, I want new runs under suffixed config names, so that the
    night's judged runs are never shadowed in latest-run reads.
17. As a POC operator, I want the resplit deterministic and loud, so that the same
    seed always yields the same split and a routing mistake fails at build time
    instead of skewing metrics.
18. As a POC operator, I want the merged condition and augmentation policies left
    out, so that this study measures split variance only.

## Implementation Decisions

- **Unico seam nuovo**: una funzione pura in `intake` che, dati manifest, condizione
  e seed, ridisegna lo split dei soli good in-POC della condizione rimescolando tray
  interi col greedy del protocollo originale (shuffle dei tray con `random.Random(seed)`,
  aggiunti in val finché l'accumulo è sotto `int(n_good · 0.2)`); tutto il resto —
  scrap, gray, esclusi, colonne — passa indenne. Read-side copy della write-side
  `assign_split` di prep (che resta congelata): stessa convenzione già usata per il
  grammario dei verdict e per merged.
- Contratto della funzione: deterministica da (righe, seed), no I/O, no variabili
  globali; torna una copia del manifest con la colonna split riscritta sui good.
  Loud assert: conteggi good conservati per condizione (forate 686, non_forate 963),
  nessuna riga creata/persa, solo i good cambiati; val-good ≥ 50 (sotto la soglia il
  quantile al 5% degenera).
- Gestione collisioni: a parità di greedy, seed diversi possono produrre lo stesso
  val-tray set (forate ha 4 tray good; val = 1–2 tray). Il notebook verifica che i 3
  assignment — e l'originale a seed 42 — siano distinti fra loro; su collisione avanza
  il seed di 1 finché distinti (deterministico e documentato).
- L'assignment per seed è salvato in `poc_output/split_assignments_seed<k>.csv`
  (rel_path → split); i run dir registrano solo scores.csv, che riflette il risplit,
  ma l'audit esplicito vive nel file.
- **Run**: 6 totali (3 seed × 2 condizioni), guidate dal notebook in-process
  (stile run_experiments: knob in testa, un run alla volta, liberazione VRAM fra run)
  attraverso il seam esistente `runner.run_design`.
- `PocConfig` dei run nuovi: crop_margin_px 120, sequential 8192×5, augmentation
  none, gray_split none, score_sigma 4.0, **fpr_target 0.05** — il metrics.json nasce
  alla soglia 5%. Il fpr_target non entra nella ricetta del bank: la cache non è
  toccata; liste di training nuove producono comunque hash nuovi (bank freschi
  automatici, nessun riuso stantio).
- Vista di scoring nel poc dei run: `score_pool="toppct"` per c6 (score_toppct 0.01
  di default), `score_pool="max"` per c4g1696. Design entries: c6 = 768, layer1+2;
  c4g1696 = 1696, layer2+3; crop sì, rotation e tiling no, come i gemelli notturni.
- Nomi config suffissati: `c6s1..s3`, `c4g1696s1..s3` — il match ancorato di
  `latest_run_dir` esige l'uguaglianza esatta del resto del nome, quindi i gemelli
  giudicati dalla notte non possono mai essere ombreggiati.
- **Tabella finale** (una cella del notebook, nessun verdetto): righe = 2 condizioni ×
  (seed 42 + seed 1, 2, 3). Per i run nuovi legge metrics.json (threshold, auroc,
  f1_max, recall per famiglia, median_ms — nati a 5%) e calcola da scores.csv recall
  generale e precision generale alla soglia del run. Per le righe di ancoraggio
  ricalcola tutto dai scores.csv storici alla soglia quantile 5% dei loro val-good
  (forate c6 toppct: run 20261128_042013; non_forate c4g1696 max: run 20261128_052604)
  via `evaluation.threshold`, come la cella 5% di night_results.
- Definizioni della tabella: recall generale = frazione di tutti gli scrap ≥ soglia
  (ammaccatura+bave+graffio+untagged, lo stesso pool di evaluate_run); precision
  generale = scrap ≥ soglia / (scrap ≥ soglia + val-good ≥ soglia); AUROC e F1-max
  sono threshold-free (negativi = val-good, positivi = tutti gli scrap).
- Colonne: seed, threshold, fpr realizzato, auroc, f1_max, recall generale, precision
  generale, n train good, n val good, recall_ammaccatura, recall_bave, recall_graffio,
  recall_untagged, median_ms.
- Notebook nuovo alla root del repo (stile dei notebook esistenti: import dai moduli
  flat, knob in testa), nome `split_consistency.ipynb`.

## Testing Decisions

- Un buon test verifica comportamento esterno, mai interni: costrutti DataFrame
  sintetici CPU-only (nessun file, nessuna GPU) e attraversa il seam della funzione
  pura, verificando il contratto dei bucket attraverso `intake.split_rows` — la
  stessa selezione che il runner consumerà.
- Prior art: `tests/test_merged_builder.py` (replica sintetica spec-shaped, assert di
  determinismo/invarianti/conteggi via loud assert), `tests/test_intake_gray_split.py`
  e `tests/test_intake_val_scrap.py` per lo stile degli intake test; `test_threshold.py`
  copre già la regola quantile usata dalla tabella.
- Casi coperti per la nuova funzione: determinismo (stesso seed → stesso split),
  tray interi (nessun tray a cavallo), conservazione dei conteggi e delle righe non
  good, esclusione frame-clipped preservata a valle, nessuno scrap spostato in val,
  guardia val-good ≥ 50 (violazione → errore esplicito), assignment distinti fra seed
  con avanzamento deterministico su collisione.
- Verifica di esecuzione end-to-end: è la corsa vera — i 6 run del notebook sono
  l'evidenza (nessun test GPU); i tempi attesi sono ~6–8 min per run c6 e ~15–20 per
  c4g1696, ~1.5 h complessive. I run lasciano i loro artifacts nei run dir standard.

## Out of Scope

- La pseudo-condizione merged e ogni confronto col suo verdetto.
- Arm di augmentation/gray_split, rescoring multi-vista: una sola vista per config
  (quella del leader).
- Controllo del noise floor cudnn (il repeat a split fisso per non_forate): l'utente
  l'ha ritirato — lo spread misurato va letto come split + rumore lumped; il blocco R
  resta l'unica evidenza di rumore zero, valida per il forate.
- Logiche di verdetto/go-no-go sulla tabella: la lettura è a occhio.
- Riscrittura del dataset tree o del manifest su disco: il resplit vive in memoria e
  nei CSV di assignment.
- Comparabilità 1:1 dei numeri nuovi con la leaderboard storica a 2%: presa atto della
  rottura (split diversi); l'ancoraggio è il confronto fra righe della tabella.
- Qualunque cambiamento a prepare_dataset.py, runner.py, evaluation.py: la spec
  tocca solo intake (nuova funzione), tests e il notebook nuovo.

## Further Notes

- **Il seed di fit è inerte**: con augmentation none il bank è funzione pura della
  lista di training e della ricetta; il blocco R (c6var0/1/2, bank freschi) ha
  prodotto metriche identiche alla quarta decimale. La variazione fra i repeat di
  questa spec viene tutta dalla composizione train/val dei good e dalla ricalibrazione
  della soglia — mai dal seed globale del fit.
- **Assenza di scrap in val, stato attuale**: nel manifest per-condizione ogni scrap
  ha split=test; val = solo good (213 forate / 362 non_forate). Le metriche di
  `evaluate_run` poolano comunque tutti gli scrap come positivi a prescindere dal
  bucket, quindi tenere gli scrap in test non cambia le metriche — cambia solo
  l'etichetta bucket. Deciso: niente scrap in val, test congelato fra seed.
- **Struttura a tray good** (verificata sul manifest): forate 4 tray — 50 (train),
  187 (train), 213 (val, il tray AR230524155335), 236 (train); non_forate 9 tray —
  val oggi = 2+239+51+70 = 362. Il greedy a seed variabile produce val di dimensione
  variabile (forate: 187–286; non_forate: ~158–362); la colonna n val-good rende
  leggibile a occhio la qualità della calibrazione di ogni riga.
- Il quantile al 5% su val-good piccoli ha step grossolani (un val da 187 good ha
  step ~0.5%): il FPR realizzato in tabella può discostare dal 5% nominale — è il
  dato, non un errore.
- I numeri di ancoraggio citati (0.9603 toppct forate c6, 0.9455 max non_forate
  c4g1696) sono alla soglia 2% nei loro metrics.json: le righe di ancoraggio della
  tabella li ricalcolano al 5% dai scores.csv — non confrontare i due praticelli.
