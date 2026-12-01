# Spec — `backbone_ab.ipynb`: A/B backbone resnext50_32x4d vs wide_resnet50_2

Data: 2026-11-30 · Provenienza: sessione di grilling (round 1 Q1–Q8 + round 2 Q1–Q3 confermati dall'utente, vedi §2)
Status: ready-for-agent · Implementazione: notebook nuovo, nessuna modifica ai moduli flat esistenti

## Problem Statement

Il gemello PatchCore usa `wide_resnet50_2` per default. I leader per condizione
— forate c6 (768 px, L12, toppct: AUROC 0.9603, recall bave 0.604) e non_forate
c4g1696 (1696 px, L23, max: AUROC 0.9455, recall graffio 0.667) — hanno stabilito
che il segnale è texture fine a stride piccolo, ma non sappiamo se il tetto
residuo sia il backbone o altro (risoluzione/stride per forate, aggregazione
delle mappe per non_forate). Le conv raggruppate di `resnext50_32x4d` promettono
più diversità di filtri di texture a costo, dimisioni feature e VRAM identici:
è il candidato backbone con il miglior rapporto probabilità/costo su entrambe le
condizioni, mai testato su nessuna ricetta del POC.

## Solution

Un notebook nuovo, `backbone_ab.ipynb`, che:

1. fitta **4 bank resnext** — leader per condizione + una config comune
   (c4g1024) girata identica su entrambe le condizioni, così il confronto
   backbone esiste anche a piedistallo pari;
2. legge i **controlli WRN dai CSV delle notti esistenti** (era crop-120) —
   zero refit, zero rescoring dei bank WRN;
3. produce una **tabella A/B** unica con il criterio di adozione scritto a
   priori (§Criterio) e un summary CSV dedicato.

## Criterio di adozione (scritto prima dei numeri)

`resnext50_32x4d` sostituisce `wide_resnet50_2` come gemello se, a parità di
FPR ≤ 2.35% (target di studio 2% + il rumore dei leader osservati):

- **ΔAUROC ≥ +0.01** e/o **Δrecall ≥ +0.05** su bave (forate) o graffio
  (non_forate),
- **senza regressione** sull'altra condizione.

Altrimenti WRN-50-2 resta e la conclusione del test è: "il tetto non è il
backbone" → la direzione resta risoluzione/stride (forate) e scoring/
aggregazione delle mappe (non_forate).

## User Stories

1. As a researcher, I want the notebook to fit fresh resnext banks for the two per-condition leader recipes, so that the backbone swap is tested on each condition's best-known footing.
2. As a researcher, I want a common recipe (c4g1024, 1024 px, layer2+3) run identically on both conditions, so that the backbone comparison exists also without per-condition recipe confounds.
3. As a researcher, I want the WRN control rows read from the existing night summary CSVs (crop-120 era only), so that zero GPU time is spent refitting or rescoring controls.
4. As a researcher, I want toppct evaluated only on the forate leader bank (max + toppct on the same bank), so that the documented +0.037–0.060 toppct delta is checked on resnext at rescoring-only cost.
5. As a researcher, I want the adoption criterion written in the spec before any result exists, so that the verdict cannot be decided post-hoc on noise.
6. As a researcher, I want sequential fits with a log line per run and fail-continue on error, so that a 1696-px OOM does not kill the remaining arms.
7. As a researcher, I want banks and run dirs under new `-rx` names, so that reruns reuse fitted banks from cache and the WRN namespaces stay untouched.
8. As a researcher, I want the A/B summary written to a dedicated CSV, so that the night-run summary series stays untainted.
9. As a researcher, I want the final table showing AUROC, F1, recall per family and FPR for resnext next to the WRN references, so that the verdict is readable at a glance.
10. As a researcher, I want the backbone to flow only through the study-level config (a replace of the backbone field), so that no flat module needs to change.
11. As a researcher, I want the bank recipe of every resnext bank to record the new backbone, so that cache hits and bank identity stay correct by construction.
12. As a researcher, I want the forward batching left at its default auto-scaling, so that activation memory behaves exactly as on WRN (identical per-stage shapes) without new knobs.
13. As a researcher, I want per-run timing in the log, so that the latency budget of a possible backbone adoption is measurable from the run itself.
14. As a researcher, I want the notebook re-runnable end-to-end, so that cache hits make the second run cost only the missing arms.

## Decisioni chiuse (grilling)

| Q | decisione |
|---|---|
| R1-Q1 | Scope: leader per condizione (forate c6 768/L12; non_forate c4g1696 1696/L23) **+ config comune c4g1024 (1024/L23) su entrambe le condizioni** — scelta perché non umilia nessuna condizione (forate 0.7949 / non_forate 0.9062 su WRN) ed è l'unica candidate con riferimenti WRN crop-120 già presenti per entrambe |
| R1-Q2 | Pooling: max+toppct solo sul leader forate (stesso bank, rescoring a costo ~zero); max altrove (toppct già noto negativo su non_forate: 0.9062 → 0.8529) |
| R1-Q3 | Controllo WRN: **solo lettura da CSV** esistenti (era crop-120: notte 20261128 + c6var* 20261130; le righe 20261126/27 sono era crop-220 e vanno escluse) — nessun refit, nessun rescoring |
| R1-Q4 | Solo `resnext50_32x4d`; `resnext101_32x4d` è fase 2 da decidere coi risultati (il width per-bottleneck del 50_32x4d coincide col WRN-50-2: stesse forme di attivazione, stessa VRAM — vincolo critico a 1696 dove L123 ha già OOM-ato) |
| R1-Q5 | Una bank per condizione; arm varianza (come il blocco R var0-2) solo se resnext resulta ≥ WRN |
| R1-Q6 | Notebook nuovo `backbone_ab.ipynb`, stile `patchcore_regionale` (knob in testa, `%autoreload 2`), **zero modifiche a runner.py** — il backbone passa via replace del campo study-level |
| R1-Q7 | Output: `poc_output/backbone_ab_summary.csv` + tabella finale nel notebook; le CSV delle notti restano proprietà di night_run.py |
| R1-Q8 | Spec + criterio di adozione prima del codice (questo file) |
| R2-Q1 | Config comune = c4g1024 (1024 px, L23, max) |
| R2-Q2 | Matrice: 4 fit resnext — `c6rx` (forate), `c4g1696rx` (non_forate), `c4g1024rx` × 2 condizioni; stima ~15 min (768) + ~30 min ×2 (1024) + ~60–90 min (1696) ≈ 2–3.5 h |
| R2-Q3 | Meccanica: fit sequenziali fail-continue (log per run, OOM non blocca), FORWARD_BATCH al default (autoscala 8@1024 / 3@1696), bank in cache → notebook rilanciabile |

## Implementation Decisions

- **Seam unica, esistente, al massimo livello**: il notebook è un consumatore
  puro di `runner.run` — lo swap di backbone viaggia nel campo study-level
  (`PocConfig.backbone`) attraverso `dataclasses.replace`; `runner.run` lo
  propaga già all'estrattore e alla bank recipe. Nessun modulo flat modificato,
  nessuna seam nuova.
- **Matrice**: 4 fit — forate `c6rx` (768, layer1+2, max+toppct), non_forate
  `c4g1696rx` (1696, layer2+3, max), comune `c4g1024rx` (1024, layer2+3, max)
  su entrambe le condizioni. I nomi `-rx` tengono bank e run dir fuori dai
  namespace WRN; la ricetta del bank include il backbone, quindi le collisioni
  di cache sono impossibili per costruzione.
- **Controlli WRN da CSV**: per forate c6 le righe `c6var0-2` (max 0.8998 /
  toppct 0.9603, notte 20261130); per non_forate c4g1696 (0.9455) e c4g1024
  (0.9062) le righe della notte 20261128. Le righe crop-220 (notti 20261126/27)
  non sono confrontabili e vanno escluse dalla tabella.
- **Batching**: `FORWARD_BATCH` al default — l'autoscala quadratica con la
  risoluzione è calibrata sulle forme di attivazione che resnext50_32x4d
  condivide esattamente con wide_resnet50_2 (width per-bottleneck 128/256/512/1024
  in entrambi, conv piene vs raggruppate).
- **Valutazione**: stessa seam del runner (`evaluation.evaluate_run` con
  fpr_target di studio); metriche AUROC, F1, recall per famiglia (ammaccatura,
  bave, graffio, untagged), FPR su val-good; latenza con la regola del runner
  (warmup NaN).
- **Output**: `poc_output/backbone_ab_summary.csv` (una riga per run) + tabella
  A/B finale in-notebook (8 righe: 4 config × 2 backbone, pooling inline).
- **Vincolo VRAM a 1696**: i run K L123@1696 sono falliti per VRAM su entrambe
  le condizioni — a 1696 valgono solo backbone a larghezza WRN-50-2, quindi
  nessun braccio più largo del candidato 50_32x4d.

## Testing Decisions

- Le seam non cambiano → nessun test nuovo richiesto dai moduli; il test di
  questa feature è il controllo di coerenza del notebook stesso.
- **Controllo di coerenza resnext**: ogni riga resnext della tabella deve
  coincidere con il `metrics.json` della sua run dir (stesso schema dei run
  notturni) — rileva sbilanciamenti ricetta/lettura.
- **Controllo di coerenza WRN**: le righe lette dai CSV devono riprodurre i
  valori citati in spec (0.9603/0.8998/0.9455/0.9062/0.7949) — rileva letture
  dall'era crop-220 sbagliata.
- **Meta check**: ogni bank `-rx` caricato da cache deve validare
  `backbone == "resnext50_32x4d"` nell'expected_meta (pattern dei notebook
  esistenti, che validano backbone/layers/tiling sul meta).
- Prior art: `patchcore_regionale.ipynb` (controllo `max` == metrics.json del
  run di riferimento) e le verifiche in-notebook su pezzi sintetici del ticket
  pixel-baseline 01.

## Out of Scope

- `resnext101_32x4d` e backbone più larghi (fase 2, decisione post-risultati).
- DINOv2/ViT: richiederebbero una nuova seam di estrazione (i ViT non espongono
  layer1–4) e input size multipli di 14 — esplicitamente esclusi.
- Modifiche a `runner.py`, `patchcore.py`, `scoring.py`, `evaluation.py`.
- La condizione merged, i braccia augmentazione (geo/geo_photo), il tiling, la
  rotazione e le regole di soglia (quantile/rank) restano quelli delle ricette
  di riferimento.
- Scritture nelle CSV delle notti o nelle bank WRN esistenti.

## Further Notes

- Effetto atteso modesto: l'ablation del paper (ResNet-50 vs WideResNet-50 vs
  WideResNet-101) muove l'AUROC di pochi punti. Il test vale come
  conferma/riduzione del dubbio sul backbone, non come leva principale.
- Criterio di uscita: se resnext non muove bave (forate) né ammaccatura
  (non_forate), il tetto non è il backbone — la direzione resta risoluzione/
  stride (forate) e scoring/aggregazione delle mappe (non_forate).
- I seed fissati rendono l'A/B deterministico (i var0-2 hanno prodotto numeri
  identici): ogni differenza nella tabella è segnale, non rumore.
- Glossario: le ricette usano la terminologia del repo (bank recipe, prep-time
  rule, go/no-go, operating threshold); le CSV controllo citate sono prodotto
  delle notti, il manifest resta la tabella di riferimento delle immagini.
