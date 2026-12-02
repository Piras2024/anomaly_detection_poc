# Spec — Figure masked (maschere, distribuzioni per famiglia, overlay) in `plots.py`

Data: 2026-12-01 · Provenienza: analisi di graduazione notebook → libreria (sessione
2026-12-01, notebook `patchcore_regionale_forate_image_split_masked_only.ipynb` §2/§6/§7).
I fatti citati — la duplicazione delle tre figure in tutte le generazioni, le varianti
storiche (`show_overlays_nm`, `show_overlays_ro`) che affiancano l'originale nei
notebook più vecchi — verificati sui sorgenti dei notebook.

Status: ready-for-agent

---

## Problem Statement

Tre blocchi di figura vivono in kernel, copiati in sei generazioni: il pannello di
controllo delle maschere (`show_masks`: fill + contorno delle mask proiettate,
warning per maschera vuota / crop non quadrato), la griglia di distribuzioni per
famiglia (istogrammi good vs difetto con F1 e recall nel titolo) e il blocco overlay
a 4 pannelli (`heat_overlay` + `show_overlays`: vista intera, heatmap inferno
normalizzata per-immagine, zoom a piena risoluzione attorno al max in-maschera,
overlay nello zoom, con contorno maschera e marcatore del max grezzo). Sono la parte
più voluminosa del codice duplicato (~150+ righe per generazione, con varianti
divergenti nei notebook storici) e la più esposta al drift cosmetico. `plots.py` ha
già il mandato "All POC figures" e possiede `score_distributions` — il gemello
aggregato della griglia per famiglia — ma le tre figure masked non ci sono.

## Solution

Le tre figure entrano in `plots.py` come funzioni che costruiscono e ritornano
figure (la convenzione del modulo: il chiamante decide show/save), prendendo dal
chiamante — callable e dati — tutto ciò che è knob dell'esperimento (le maschere, i
crop, i titoli, il frame degli score), e possedendo tutto ciò che è presentazione
(colori, layout, downsampling di display, colormap inferno, marcatori). La griglia
per famiglia consuma `evaluation.family_f1` dalla spec `operating-metrics` (blocked
by): un solo posto definisce l'F1 mostrato nei titoli. I notebook importano e
cancellano le definizioni inline; `native_crop`/`map_masks` restano kernel-side
(legano `MASK_KW`, `CFG`, `POC` — valori dell'esperimento) e vengono passate come
callable.

## User Stories

1. As a POC operator, I want the mask-check panel as a library figure builder, so
   that the pre-fit mask QA looks the same in every generation and none of them
   loses the empty-mask / non-square-crop warnings.
2. As a POC operator, I want the per-family distribution grid in the library, so
   that the F1 and recall in the panel titles come from the same function the
   metrics tables use.
3. As a POC operator, I want the 4-panel overlay block in the library, so that FP
   and FN reviews read the same visual language (inferno overlay, mask contour,
   raw-max marker, zoom) across generations.
4. As a maintainer of the plots module, I want the figure builders to receive
   masks and crops as callables, so that the library never absorbs the experiment's
   geometry knobs (`MASK_KW`, `POC.score_sigma`) — the mechanism/values boundary
   stays where the specs put it.
5. As a maintainer of the plots module, I want `heat_overlay` as a pure image
   helper, so that any future report script can reuse the blend without a notebook.
6. As an AFK agent implementing this, I want the blend helper testable as pure
   array arithmetic and the figure builders smoke-testable under the Agg backend,
   so that I can verify without a display or a GPU.
7. As a notebook reader, I want the display downsampling (`ds`) to stay a display
   concern inside the figure builder, so that scores keep using full-resolution
   masks while panels stay light.
8. As a maintainer of the notebook generations, I want the three inline figure
   blocks deleted from all six notebooks, so that the cosmetic drift already
   visible in the `show_overlays` variants stops.
9. As a POC operator, I want the annotation lines in the overlay titles (score,
   flag ALLARME/ok, bank, variant, soglia) supplied by the caller, so that the
   figure builder stays agnostic of which bank or variant is the headline.
10. As a future engineer, I want the mask colors (anello_esterno yellow,
    anello_interno green) and the cyan contour to be library defaults, so that the
    color vocabulary of the study is consistent everywhere it is drawn.

## Implementation Decisions

- **Seam (uno, esistente)**: `plots.py`. Nessun nuovo modulo; `plots` continua a
  importare da `evaluation` (già fa: `threshold`, `val_good_scores`).
- **`plots.heat_overlay(img, m01, alpha=0.45) -> np.ndarray`**: gemella esatta
  della funzione del notebook — blend (1 − alpha) · grayscale/255 + alpha · inferno
  (m01 già normalizzato 0-1 dal chiamante), grayscale promosso a RGB. Pura,
  array-in/array-out, nessuna figura.
- **`plots.region_masks_panel(rows, map_masks, native_crop, title, *, colors=None,
  ncol=4, ds=4)`**: gemella di `show_masks`. `map_masks`/`native_crop` sono callable
  row → (dict di maschere + chiave "square_crop") / row → immagine nativa, fornite
  dal notebook; `colors` defaulta al vocabolario dello studio
  (`anello_esterno` giallo, `anello_interno` verde). Il pannello mantiene i warning
  (⚠ per maschera `anelli` vuota o crop non quadrato), la legenda e il titolo.
- **`plots.family_score_distributions(labeled_results, defects, fpr_target)`**:
  gemella della griglia §6 cella 2 — un pannello per (label × difetto), istogrammi
  density normalizzati val-good vs difetto, tratteggiata = `evaluation.threshold`,
  F1 nel titolo via `evaluation.family_f1` (un solo posto definisce l'F1) e recall
  empirico nel titolo. La selezione dei punteggi per bucket/subset resta caller-side
  (il frame di `labeled_results` arriva già affettato come a `score_distributions`).
- **`plots.overlay_panels(recs, map_masks, native_crop, annotate, *, zoom_px,
  ds=4, contour_color="c")`**: gemello di `show_overlays` — il blocco a 4 pannelli
  per immagine (vista intera, overlay heat, zoom, overlay nello zoom; contorno
  maschera, rettangolo dello zoom, `x` sul max grezzo). `recs` sono i record del
  seam `scoring.score_rows`; `annotate(record) -> str` produce le righe di titolo
  (score, flag, bank, variante) — il notebook chiude sul suo vocabolario
  (`masked_max`, `ALLARME/ok`, nome bank), la libreria non sa nulla delle varianti.
  La normalizzazione per-immagine della heat resta dentro il builder.
- **Nessun knob di geometria in `plots.py`**: `MASK_KW`, `POC`, `CFG` non
  attraversano il confine; i callable sono il contratto.
- **Import-safe**: matplotlib backend intoccato (convenzione del modulo).
- **Migrazione notebook**: le sei generazioni sostituiscono i tre blocchi con gli
  import; le varianti storiche (`show_overlays_nm`, `show_overlays_ro`) restano nei
  notebook storici finché non vengono migrate — fuori scope qui.

## Testing Decisions

- Un buon test verifica comportamento esterno, mai interni: `heat_overlay` è
  aritmetica pura su array (grayscale → RGB, blend esatto ad alpha noto, clip di
  m01 fuori range) — assert numerici CPU-only. I tre builder di figure sono
  smoke-testati sotto backend Agg (figura ritornata, numero di pannelli atteso,
  nessun show/save salvo contratto) su frame sintetici con callable finte che
  ritornano maschere/immagini giocattolo.
- Prior art: nessun test figure esistente — il modulo è coperto per contratto
  (docstring), non per snapshot; il test si limita ai punti spec-osservabili
  (blend aritmetico, panel count, warning path via titolo/flag).
- La griglia per famiglia è testata a valle della spec `operating-metrics`: il test
  della figura verifica il numero di pannelli e che il titolo riceva l'F1 calcolato
  dalla funzione di `evaluation` (dipendenza dichiarata, non duplicata).

## Out of Scope

- La migrazione delle varianti storiche `show_overlays_nm` / `show_overlays_ro`
  (notebook `patchcore_regionale_forate.ipynb` e gemelli): restano kernel-side.
- Le figure già in `plots.py` (`score_distributions`, `contact_sheet`, audit):
  nessun cambio.
- `native_crop` / `map_masks` / `patch_grid_mask`: restano nei kernel (legano i knob
  dell'esperimento); una loro eventuale seam comune è un follow-up separato, non
  questa spec.
- Il contact sheet e le figure dei run (artefatti di `runner.run`): intoccati.

## Further Notes

- Il blocco overlay è il codice duplicato più voluminoso (oltre 70 righe per
  generazione) e l'unico con varianti divergenti dentro lo stesso notebook
  (`show_overlays` vs `show_overlays_nm` vs `_ro`): la figlia in `plots.py` le
  rende parametri, non copie.
- L'F1 nei titoli passa da `evaluation.family_f1` (spec `operating-metrics`,
  ticket bloccante): prima quella spec atterra, la griglia per famiglia non viene
  mossa — l'ordine di estrazione dichiarato nell'analisi è metrics → pool → plots
  → fit.
- Glossario: `anelli` come maschera composita; i colori della legenda restano il
  vocabolario visivo delle due regioni del glossario.
