> [2026-11-27] Superseded by .scratch/anelli-regions-night-config/spec.md: the region set is now anello_esterno/anello_interno/anelli (faccia and bordino retired), and the regional notebook rescores the night's c6 / c4g1696 banks.

# Spec — `patchcore_regionale.ipynb`: PatchCore guidato dalla diagnosi della baseline

Data: 2026-11-25 · Provenienza: sessione di grilling (decisioni Q1–Q11 confermate dall'utente, vedi §2)
Stato: approvata · Implementazione: notebook nuovo, nessuna modifica ai moduli flat esistenti

## Emendamento 2026-11-26 — stadio A sul bank 1696 (sostituisce i punti indicati)

Fatti nuovi dopo l'approvazione: il global a risoluzione nativa batte tutto il resto
(`c4notiles`: 1696, layer2+3, crop, no rotazione, coreset sequenziale 8192 →
AUROC 0.876, recall ammaccatura 0.525 / bave 0.066 / graffio 0.370, contro c5r 0.772
e il tiling nativo c4 0.706). La bava resta ferma (0.02–0.07) a 448, 1024 e 1696:
la risoluzione da sola non basta, quindi l'ipotesi di questa spec (il max delle
good è dominato dai satelliti) è la leva principale. Lo stadio A si sposta su quel bank.

| punto | prima | ora |
|---|---|---|
| Q2 base stadio A | c5r (448, rotazione) | **bank `c4notiles`** (1696, layer2+3, crop, rotazione dal meta del bank), trovato per nome in `poc_output/banks/` e validato sul meta (input_size, layers, rotation, tiling, crop_margin_px, backbone) |
| §3 knob | `INPUT_SIZE=448`, `ROTATION=True` | `CFG` = design entry del run 1696; `POC` con `crop_margin_px=120`, coreset sequenziale 8192; `TOPK_MAP` scalato per area: 16 px a 448 → `round(16·(1696/448)²)` ≈ 229 px a 1696 |
| §4 maschere | in-notebook | **`pixel_baseline.region_masks` + `project_masks`** (già implementati e testati, ticket pixel-baseline 01/03); a 1696 la scala è s = 1, il bleed 2·σ resta |
| §5 scoring | loop copiato dal runner | **`scoring.score_rows`** (stesso seam del runner) → la variante `max` riproduce il run di riferimento ed è il controllo di coerenza: AUROC e soglia devono coincidere con `metrics.json` del run `c4notiles` |
| §5 diagnostica | — | **posizione dell'argmax** della mappa grezza (satellite / bordino / anello / faccia / fuori) per val-good e per famiglia: verifica diretta dell'ipotesi satelliti |
| §5 soglia rank | 4° più alto, n=213 | k = floor(0.02·n) sul n reale di val-good (calcolato, non fissato) |
| §6 stadio B | tiling nativo ristretto col bank c4 | **rinviato**: a 1696 il global copre già la risoluzione nativa e ha battuto il tiling (0.876 vs 0.706) |
| §7.1 margin | 120 per il bank c5r | 120 per il bank `c4notiles` (stesso vincolo) |
| §7.2 rotazione | impostarla a mano | presa dal meta del bank, con assert |
| §8 letture | le bave non possono emergere in A | a 1696 il segnale bava è rappresentato: le bave **possono** emergere in A; confronto con `max` (stessa mappa, una variabile) e con baseline BORDI (AUROC bave 0.953, recall@2% 0.407) |

Il resto della spec (regioni, esclusione satelliti su ogni regione, foro centrale mai
escluso, niente scritture in `poc_output/`, niente gate automatici) resta valido.

---

## 1. Contesto e diagnosi (ciò che la baseline ha dimostrato)

| fatto | evidenza | conseguenza |
|---|---|---|
| Il segnale bave esiste a risoluzione nativa ed è localizzato (bordo foro centrale + bordo esterno) | baseline BORDI margin 220: AUROC bave 0.953 / ammaccatura 0.945 / graffio 0.974 (`baseline_med_diff.ipynb`, run 2026-11-25) | a 448 px il segnale è sotto la stride dei layer → PatchCore non lo vede: problema di input, non di modello |
| Il rumore dei good è dominato dai 4 fori satelliti rotanti | `faccia` good p99 166 vs `bordi` 142; rotazione canonica senza benefici sulla baseline | il max-score di PatchCore naviga nello stesso rumore → mascherarli leva la coda dei good senza toccare il segnale |
| Il max è fragile | bave p50 125.4 < good p99 142.4 → recall bave @FPR 2% = 0.407 | l'aggregatore di PatchCore (max della mappa) soffre lo stesso problema |
| La rotazione aiuta PatchCore ma non la baseline | c5r: recall graffio 0.333→0.593; baseline ruotata: nessun miglioramento | `rotation: true` resta nei config globali (feature-space), non nella baseline pixel |

Go/no-go di riferimento (studio §4): AUROC ≥ 0.95 · recall ≥ 90% @ FPR ≤ 2% su val-good. Stato PatchCore c5r: AUROC 0.772, recall bave 0.022.

## 2. Decisioni chiuse (grilling Q1–Q11)

| Q | decisione |
|---|---|
| Q1 | Un unico notebook a due stadi: A = riscoring mascherato di c5r (diagnosi), B = tiling nativo ristretto alle regioni informative |
| Q2 | Base config stadio A: **solo c5r** (448, layer2+3, crop, rotation — bank in cache `poc_output/banks/bank_forate_c5r_*.pt`) |
| Q3 | Maschera satelliti: riuso `framing.hole_centroids` per-immagine (passata downscalata, raggio filtrato [0.2R, 0.9R], area ≥ 100), disco = raggio foro + **16 px nativi** di margine. **Il foro centrale NON è mascherato** (lì vivono le bave) |
| Q4 | Headline aggregazione = **max su mappa mascherata** (una variabile per volta vs c5r); media top-k dei pixel mappa come riga secondaria (dalla stessa mappa) |
| Q5 | Suddivisione regionale inclusa nello stadio A: 3 score (faccia interna / anello esterno / bordino foro), soglie per-regiona |
| Q6 | Soglie: quantile 0.98 **e** rank-based (4° score val-good più alto → FPR 4/213 = 1.88%); ufficiale = rank-based |
| Q7 | Solo condizione `forate`; file `patchcore_regionale.ipynb`; stile dei notebook esistenti (import dai moduli flat, knob in testa) |
| Q8 | **Niente gate automatici**: stadio B in celle separate, l'utente decide se farlo partire |
| Q9 | Stadio B: **senza rotazione**, tile 512 / stride 384, **riuso del bank c4 in cache** (stessa distribuzione di tile → niente refit); si accetta di perdere il guadagno rotazione su graffio in B |
| Q10 | Maschera selezione tile di B = stessi parametri di A (R_IN/R_OUT, HOLE_GRAY_MAX, margine 16 px) |
| Q11 | Artefatti solo in-notebook: ~20 overlay mappa-mascherata (top per famiglia + peggiori falsi allarmi); nessuna run dir |

## 3. Struttura del notebook

1. **Intro markdown** — diagnosi (§1), decisioni (§2), avvertenze (§7).
2. **Setup** — `%autoreload 2`; import `numpy, pandas, torch, F, ndimage, roc_auc_score, tqdm, display`; `evaluation, framing, patchcore, runner, tiling`; `ROOT = runner.find_root()`; `runner.set_seed(42)`; lettura manifest (`keep_default_na=False`, parse `in_poc`); `framing.ensure(..., crop_margin_px=120, crop_mode="auto")` (cache esistente).
3. **Knobs** — `CONDITION="forate"`, `DEFECTS`, `INPUT_SIZE=448`, `LAYERS=("layer2","layer3")`, `ROTATION=True`, `CROP_MARGIN_PX=120` (vincolo: deve matchare il bank c5r, vedi §7.1), `SIGMA_MAP=4.0` (= `PocConfig.score_sigma`), `SAT_MARGIN_PX=16`, `R_IN,R_OUT=0.85,1.06`, `HOLE_GRAY_MAX=80`, `HOLE_DILATION=30`, `TOPK_MAP=16`, `FPR_TARGET=0.02`, `RUN_STAGE_B=False`, `TILE_SIZE=512`, `TILE_STRIDE=384`, `OVERLAY_N=20`.
4. **Stadio A — carico bank** — `patchcore.load_bank(bank c5r più recente, expected_meta={"backbone": "wide_resnet50_2", "layers": ["layer2","layer3"], "tiling": False})`.
5. **Stadio A — maschere per-immagine** (§4).
6. **Stadio A — scoring + tabelle** (§5).
7. **Letture** — confronto con c5r e baseline BORDI.
8. **Stadio B — scoring tile ristretto** (§6) — eseguire solo su decisione umana.
9. **Overlay** (§7).
10. **Rank-based threshold helper + sweep** FPR 0.5/1/2/5%.

## 4. Maschere per-immagine (stadio A)

Tutte le maschere sono **per-immagine** e derivano dal frame (ruotato se `ROTATION`, via `framing.load_aligned`) — mai dal cache, perché la posizione dei fori è per-pezzo:

1. decode frame (ruotato se richiesto) → `small = img[::4, ::4]`;
2. pezzo: `cx, cy, d` dalle colonne framing (`bbox_x + d/2`, `bbox_y + d/2`, `bbox_d`); se bbox non misurato → fallback rect fisso (già in `crop_x/y/w`), maschere sul rettangolo fisso con raggio `R_FALLBACK = 730`;
3. **satelliti**: `framing.hole_centroids(small, cx, cy, d/2, downscale=4)` → per ogni centro: disco `rr ≤ r_hole + SAT_MARGIN_PX`, con `r_hole` stimato per-componente (area equivalente: `r = sqrt(area/pi) * downscale`); se < 1 foro trovato → nessuna esclusione (log del conteggio);
4. **bordo foro centrale**: componente scura (`img < HOLE_GRAY_MAX`) contenente il centro crop (fallback: componente più vicina al centro), dilatata `HOLE_DILATION` px — identica alla baseline;
5. **regioni native** (dal centro pezzo, `r = d/2`): `faccia` = `rr ≤ R_IN·r` · `anello` = `R_IN·r ≤ rr ≤ R_OUT·r` · `bordino` = maschera del punto 4; union = `rr ≤ R_OUT·r` ∪ bordino;
6. **esclusione satelliti** applicata a OGNI regione (un foro satellite a 0.9R tocca l'anello interno);
7. **proiezione sulla griglia mappa 448**: 1696→448 non è intero → calcolare le maschere direttamente sulla griglia mappa con i parametri scalati: `s = 448/1696`; `rr_map` = mgrid in px nativi (`(x - w/2)·(1/s)`); centri satelliti `c·s`; raggio disco `(r_hole + SAT_MARGIN_PX)·s` **+ bleed 2·SIGMA_MAP** (la gaussiana della mappa fa uscire i valori del foro dal disco: σ=4 su mappa → dilatazione extra ~8 px mappa); bordino: campionamento nearest della maschera nativa alla griglia mappa (`mask_map = mask_native[(yy/s).astype(int), (xx/s).astype(int)]`).

## 5. Stadio A — scoring e tabelle

Riprodurre esattamente il branch globale di `runner.run` (runner.py:324-340) ma **conservando la mappa**:

```
loader = DataLoader(PocImageDataset(rows, 448, ROOT, rotation=True), batch_size=8, num_workers=0)
f = extractor(x)                       # (B, D, 56, 56)
m = bank.score_image(f[j])             # (56, 56)
amap = F.interpolate(..., size=(448, 448), bilinear) + gaussian_filter(SIGMA_MAP)
```

Aggregazioni (dalla stessa mappa, stessa maschera valid = `union & ~satelliti`):

| variante | score |
|---|---|
| `c5r` (riferimento) | da `poc_output/runs/*_forate_c5r/metrics.json` |
| **`masked_max`** (headline) | `amap[valid].max()` |
| `masked_topk` | media dei `TOPK_MAP` pixel più alti in `valid` |
| `region_{faccia,anello,bordino}` | max per regione (`regione & ~satelliti`) |

Bucket: val/test/gray come il runner; `latency_ms` con la stessa regola (warmup prima immagine NaN) — qui in-notebook non è vincente ma si misura lo stesso.

Valutazione per variante → `evaluation.evaluate_run(res, fpr_target=FPR_TARGET)` **+ colonna rank-based**: `thr_rank = sorted(val)[-4]`, recall per famiglia a quella soglia, FPR = 4/213. Tabella finale: una riga per (variante × soglia), colonne AUROC/recall×3/FPR — con righe di confronto c5r e, opzionalmente, baseline BORDI (riscoring inline del solo `bordi`, ~40 s, funzione importabile dal notebook baseline).

## 6. Stadio B — tiling nativo ristretto (celle separate, `RUN_STAGE_B=False` di default)

1. `bank_c4 = patchcore.load_bank(bank_forate_c4 più recente, expected_meta={..., "tiling": True, "tile_size": 512, "tile_stride": 384})`;
2. per-immagine (nessuna rotazione): `img = tiling.load_gray(path, crop)`; `mask_union` nativa (union §4.5 ∪ bordino, dilatata `SAT_MARGIN_PX`, **prima** dell'esclusione satelliti — l'esclusione vale sull'aggregazione, non sulla scelta tile);
3. tile tenute se `mask_union[ty:ty+ts, tx:tx+ts].any()`; se zero tile → fallback tutte (come `score_image_tiled`);
4. canvas come `tiling.score_image_tiled` (max per-tile su canvas, gaussiana, upsample a tile size);
5. aggregazioni: `masked_max` su `valid`, top-k tile (media top-3 dei tile score, come c4), regioni native (non proiettate: qui canvas è nativa);
6. valutazione identica alla §5; confronto diretto con c4 (1451 ms) per la latenza attesa: le tile tenute sono una frazione → riportare il conteggio tile/immagine.

## 7. Pitfall e avvertenze (ciascuna è un bug già visto o ad alto rischio)

1. **`CROP_MARGIN_PX` deve essere 120 nello stadio A**: il bank c5r è fittato su crop 1696 (margin 120). Margin 220 → crop 1896 → off-distribution per il bank. (Il knob 220 era del notebook baseline, qui non va usato.)
2. **`rotation=True` nel dataset dello stadio A**: il bank c5r è fittato su frame ruotati (`PocImageDataset(rotation=True)`); `load_bank(expected_meta=...)` valida backbone/layers/tiling ma NON rotation → non fidarsi, impostarlo a mano.
3. **Bleed della gaussiana**: mascherare il disco foro senza dilatazione extra lascia sfuggire i valori alti del bordo foro nella mappa smussata → dilatazione ≥ 2·SIGMA_MAP (§4.7).
4. **Scala non intera 1696→448**: niente slicing `[::4]` sulle maschere; griglia mappa con parametri scalati (§4.7).
5. **Righe senza fori validi**: `hole_centroids` può restituire [] (fallback c5r: 14 immagini) → nessuna esclusione, non un crash; loggare il conteggio.
6. **Il foro centrale non va mai escluso**: è lì che la baseline localizza le bave.
7. **Bank c4 senza rotazione**: in B non passare `align_row` a `load_gray` (il bank è fittato su tile non ruotate).
8. **Niente scrittura in `poc_output/`** (tranne nulla): tutto in-notebook; `framing.ensure` può riscrivere solo i suoi cache legittimi.
9. **Soglia rank-based con n=213**: 4° più alto = 1.88% ≤ 2%; documentare la scelta k = floor(0.02·213) = 4.

## 8. Criteri di lettura (non gate automatici)

- Stadio A conferma la diagnosi se `masked_max` migliora AUROC ≥ +0.05 su almeno una famiglia vs c5r (0.772) → lo stadio B diventa interessante.
- Le bave non possono emergere in A (segnale non rappresentato a 448): il loro numero va cercato solo in B, confrontato con baseline BORDI (AUROC 0.953, recall@2% 0.407).
- I recall@FPR restano l'unica metrica go/no-go; l'AUROC è diagnostico.
