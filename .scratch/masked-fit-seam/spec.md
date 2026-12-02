# Spec — Seam di fit masked in `patchcore.py` (stream + policy del bank)

Data: 2026-12-01 · Provenienza: analisi di graduazione notebook → libreria (sessione
2026-12-01, notebook `patchcore_regionale_forate_image_split_masked_only.ipynb` §3).
I fatti citati — `MaskedPatchStream` definito "il gemello masked di `_FeatureStream`",
il pin cuDNN ripetuto nel notebook perché `sequential_coreset` è chiamato direttamente,
la meta bookkeeping e il fill assert — verificati sui sorgenti del notebook e di
`patchcore.py`.

Status: ready-for-agent

---

## Problem Statement

Il fit masked (policy `anelli`: solo i patch con centro negli anelli entrano nello
stream del coreset sequenziale) vive in kernel come `MaskedPatchStream` + `fit_bank`:
lo stream è dichiarato "il gemello masked di `_FeatureStream`" ma ne duplica il
contratto (ri-iterabile, `patches_per_epoch`, niente di un batch sopravvive al yield)
in una copia senza test; il pin/restore deterministico cuDNN è rifatto nel notebook
con try/finally perché la chiamata diretta a `sequential_coreset` bypassa il fit del
modulo (che "pina cuDNN dentro il modulo"); la meta bookkeeping (`patch_mask`,
`patch_mask_kw`, `patch_grid`, `fit_tag`) e il fill assert (`bank.shape[0] ==
coreset_size`) sono orchestrati a mano. Sei generazioni di notebook copiano il tutto.
La lettura pre-registrata del knob `CORESET_SIZES` (ramo (a)) dice che a parità di
metriche "il candidato è il fit full (segue la spec di graduazione a module/runner per
il supporto della policy)": la graduazione richiede che il meccanismo masked esista
nella libreria — a prescindere da quale policy vincerà.

## Solution

Il meccanismo masked entra in `patchcore.py` accanto a `_FeatureStream`, con lo
stesso contratto, e `MemoryBank.fit` acquisisce il ramo masked: quando il chiamante
passa le maschere di patch, il fit standard (loader del runner, ricetta unica da
`bank_recipe_for`, stream-cache fp16, pin cuDNN dentro il modulo) percorre lo stream
masked invece di quello a griglia piena, fonde la meta extra del chiamante e alza un
errore esplicito su fill incompleto. Il notebook riduce `fit_bank` alla costruzione
delle maschere (caller-side: geometria = knob) e a una chiamata al fit del modulo; il
try/finally cuDNN, lo stream privato e l'orchestrazione di meta escono dal kernel. La
policy (quale tag → quale policy/taglia) resta un knob del notebook: la libreria
offre il meccanismo, non la scelta.

## User Stories

1. As a maintainer of the sequential builder, I want the masked stream beside
   `_FeatureStream` with the same contract (re-iterable, `patches_per_epoch`, nothing
   of a batch survives the yield), so that the builder's memory and determinism
   guarantees have one owner instead of six kernel copies.
2. As a POC operator, I want `MemoryBank.fit` to accept per-image patch masks, so
   that the `anelli` policy goes through the same seam, recipe and cache discipline
   as the full fit.
3. As a POC operator, I want the deterministic cuDNN pin/restore to happen inside
   the fit path for the masked branch too, so that no notebook can forget it and no
   try/finally clutters the kernel.
4. As a POC operator, I want the caller's fit metadata (mask kind, mask fractions,
   patch grid, fit tag) merged into `bank.meta`, so that an in-memory bank stays
   auditable exactly like today without the library inventing vocabulary.
5. As a POC operator, I want an incomplete coreset fill to fail loudly (naming the
   tag, observed and wanted size), so that a broken mask geometry can never
   produce a silently short bank.
6. As an AFK agent implementing this, I want the masked stream and the masked fit
   branch testable with tiny synthetic loaders and extractors, so that I can
   verify selection, determinism and bookkeeping without the dataset or a full fit.
7. As a maintainer of the notebook generations, I want `MaskedPatchStream` and the
   `fit_bank` plumbing deleted from all six notebooks, so that the fit mechanism
   cannot drift between generations.
8. As a maintainer of the runner, I want `runner.run` untouched, so that the night
   pipeline (full-grid fit, bank files in `poc_output/`) keeps its exact seam.
9. As a POC operator, I want the empty-mask rows filtered and counted caller-side
   (as today), so that the experiment owns the audit print ("scartate per maschera
   vuota") and the library only ever sees a drawable stream.
10. As a future engineer, I want the policy knob (`anelli` vs `full`) to stay
    notebook-side, so that the pre-registered reading (a)/(b)/(c) remains the
    operator's decision and the library states no winner.
11. As a POC operator, I want the patch-grid stride derivation (`layer1` → 4, else
    8) as a library helper beside `forward_batch_size`, so that the layer-design
    knowledge is stated once in the module that already owns it.
12. As a reader of the fit logs, I want the masked fit to report patches seen,
    replacements and epochs exactly like the full fit, so that the two policies'
    logs are directly comparable.

## Implementation Decisions

- **Seam (uno, nuovo, dentro il fit esistente)**: `MemoryBank.fit` cresce di due
  parametri opzionali — `patch_masks=None` e `fit_meta=None`. `patch_masks` mappa
  l'identità delle righe del loader (rel_path) → maschera booleana sulla griglia
  patch (shape `(PATCH_GRID, PATCH_GRID)`), precalcolata dal chiamante con
  `pixel_baseline.project_masks` + `region_variant_mask` sulla SUA griglia: la
  libreria non ricalcola geometria e non acquisisce frazioni. `fit_meta` è un dict
  caller-side fuso in `bank.meta` dopo il fit (il notebook passa `patch_mask`,
  `patch_mask_kw`, `patch_grid`, `fit_tag` — vocabolario dell'esperimento, mai
  costanti della libreria).
- **`patchcore.MaskedPatchStream`** diventa pubblica, gemella di `_FeatureStream`:
  costruita con (rows, masks, extractor, loader factory, device); ogni epoca
  rilancia loader → extractor e per ogni immagine tiene le righe `(n, D)` con la
  maschera accesa (`feats[j][mask]`), concatenando il batch; `patches_per_epoch`
  noto alla costruzione (la somma delle maschere) — contratto `StreamCache` onorato
  prima ancora del primo batch; niente di un batch sopravvive al yield (stessa
  disciplina `del` di `_FeatureStream`). Le maschere sono precalcolate: una
  decodifica per immagine, riusata per tutte le epoche.
- **Ramo masked dentro `MemoryBank.fit`**: con `patch_masks` fornite, il branch
  sequenziale costruisce la `MaskedPatchStream` dal loader del runner (stesso
  `poc_image_loader`, stesso `prep_variant` della ricetta) invece di
  `_FeatureStream`; pin/restore deterministico cuDNN identico a quello del branch
  full (dentro il modulo, try/finally); stream-cache fp16 gestita come oggi
  (effimera, stessa chiave di ricetta).
- **Fill loud**: a fine fit, `bank.shape[0] == recipe["coreset_size"]` è assert del
  modulo con messaggio esplicito (osservato vs voluto) — il check del notebook
  (`{tag}: fill incompleto`) sale in libreria per entrambi i rami.
- **`patchcore.patch_stride(layers)`**: helper che deriva lo stride della griglia
  patch dai layer (4 se `layer1` è presente, altrimenti 8 — la regola del docstring
  dell'extractor), accanto a `forward_batch_size` che già incapsula la stessa
  conoscenza di disegno. I notebook sostituiscono il ternario inline.
- **Policy fuori dalla libreria**: nessun enum `anelli|full` in `PocConfig`, nessun
  cambio a `runner.run`, `bank_recipe_for`, `bank_recipe`: il knob resta
  `CORESET_SIZES` nel notebook, la scelta policy/taglia produce o il fit standard o
  il fit masked con `patch_masks`.
- **Filtro maschere vuote caller-side**: il notebook continua a scartare e contare
  le righe con maschera vuota prima del fit (l'assert "nessun patch negli anelli sul
  train — geometria rotta" resta kernel-side, è un controllo del disegno).
- **Import-safe**: nessun side effect a modulo caricato; i flag cuDNN sono
  manipolati solo dentro il fit.
- **Migrazione notebook**: le sei generazioni sostituiscono `MaskedPatchStream` e il
  corpo di `fit_bank` con la chiamata al fit del modulo; il try/finally cuDNN e
  l'arricchimento di meta spariscono dal kernel (restano i due campi di audit
  passati via `fit_meta`).

## Testing Decisions

- Un buon test verifica comportamento esterno, mai interni: stream e fit branch
  testati con loader/extractor sintetici giocattolo (tensore piccolo, griglia
  patch minuscola), maschere sintetiche, CPU — niente dataset, niente GPU, niente
  forward reale.
- Prior art: `tests/test_sequential_coreset.py` (il builder: stesse fixture
  sintetiche, stessi assert su determinismo e conteggi), `tests/test_runner_coreset_mode.py`
  (il seam del runner, da lasciare verde), `tests/test_forward_batch.py` (la
  conoscenza layer-design accanto a cui vive `patch_stride`).
- Casi coperti stream: selezione corretta (solo le righe mascherate, ordine di
  riga/immagine, concatenazione `(n_masked, D)`); ri-iterabilità (due epoche →
  batch identici bit a bit, stessa `patches_per_epoch`); niente leakage tra epoche
  (il contatore di epoca avanza, il contenuto no); maschere precalcolate (una
  decodifica per immagine — osservabile dal conteggio delle chiamate del loader
  finto); `patches_per_epoch` noto prima del primo batch.
- Casi coperti fit branch: `patch_masks` fornite → il bank consuma solo patch
  mascherati (conteggio `patches_seen` della meta); `fit_meta` fuso in `bank.meta`
  senza sovrascrivere le chiavi di ricetta; fill incompleto (ricetta più grande
  dello stream) → errore esplicito con osservato/voluto; pin cuDNN ripristinato
  anche su eccezione; ramo full invariato (nessuna `patch_masks` → comportamento e
  meta di oggi, bit a bit sui fixture esistenti).
- Casi coperti `patch_stride`: `(layer2, layer3)` → 8; con `layer1` → 4; tuple
  arbitrarie/ordini diversi → stessa regola.

## Out of Scope

- Il knob di policy in `PocConfig` e il supporto in `runner.run`/`run_design`: la
  graduazione module/runner segue il verdetto della lettura pre-registrata (ramo
  (a)/(b)/(c) dell'header del notebook) — questo spec prepara il meccanismo, non
  decide la policy.
- La scrittura di bank masked su disco (`poc_output/banks/`): i bank restano in
  memoria nei notebook; `save_bank`/`load_bank` non cambiano.
- `pixel_baseline.py` (geometria) e `preprocessing.py` (prep): nessun cambio.
- Le aggregazioni in-maschera al punteggio e le figure: spec `masked-score-pool` e
  `masked-region-plots`.
- Il filtro e la contabilità delle righe con maschera vuota: resta caller-side.

## Further Notes

- L'header del notebook pre-registra che il ramo (a) "segue la spec di graduazione a
  module/runner per il supporto della policy": questo spec È il primo passo di
  quella graduazione (meccanismo prima del knob) — si commenta da solo anche se il
  verdetto dovesse essere (b) o (c), perché elimina sei copie del gemello masked e
  mette il contratto di `_FeatureStream` sotto test.
- Il contratto `StreamCache` ("the source must publish `patches_per_epoch` after
  its first batch") resta soddisfatto con margine: lo stream masked lo pubblica
  alla costruzione. La cache fp16 della ricetta resta usabile per il ramo masked
  (le epoche sono identiche per costruzione: augmentation "none", maschere fisse).
- Glossario: Bank recipe (identità del bank, invariata), prep-time rule (il loader
  del runner la applica identicamente nei due rami), anelli (il composito delle
  maschere che il chiamante precalcola).
