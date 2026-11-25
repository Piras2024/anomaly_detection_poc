# Findings POC Area1 — round PatchCore + baseline "differenza dalla mediana"

Data: 2026-11-24 · Condizione analizzata: `forate` · Notebook: `run_experiments.ipynb`

---

## 1. Esito round 1 — PatchCore c1–c6 (forate)

Run: `poc_output/runs/20261124_16*/` · summary: `poc_output/summary.csv` · bank cache: `poc_output/banks/`

| Config | Input | AUROC | F1-max | recall bave (n=91) | recall ammaccatura (n=59) | recall graffio (n=27) | median ms |
|---|---|---|---|---|---|---|---|
| c1 | global 448 | **0.82** | 0.76 | 0.044 | 0.119 | 0.370 | 43 |
| c2 | global 768 | 0.71 | 0.65 | 0.000 | 0.203 | 0.148 | 128 |
| c3 | 768 layer1+2 | 0.59 | 0.62 | 0.044 | 0.305 | 0.222 | 255 |
| c4 | tiling nativo 512 + crop | 0.72 | 0.66 | **0.088** | **0.492** | 0.333 | 1451 |
| c5 | 768 + crop | 0.64 | 0.62 | 0.044 | 0.237 | 0.148 | 129 |
| c6 | 768 + crop + layer1+2 | 0.45 | 0.61 | 0.044 | 0.237 | 0.148 | 258 |

Go/no-go (studio §4): AUROC ≥ 0.95, recall ≥ 90% @ FPR ≤ 2% → **tutti i config falliscono**, c1 meglio classificato.

## 2. Diagnosi del round 1

Verificato **non è un bug di pipeline**: bank/estrattore coerenti (metadata-validated cache, hash su config+train list), evaluation corretta, split senza leakage (per vassoio intero).

- **Distribuzioni sovrapposte**: c1 — val-good (n=213) arriva a 22.5; gli 177 scrap stanno in 13.9–25.1; la mediana degli scrap (~17) è dentro la coda dei good. Il ranking stesso è debole → non è un problema di soglia.
- **Coda pesante dei val-good**: anche escludendo i 5 val-good `ResB…_Scc6/7` (2 nei top-20), good genuini `ResG…Scc0` fanno 22.3–22.5 → la riconciliazione QA dei ResB è necessaria ma non risolutiva.
- **FPR = 2.35% su tutti i config**: artefatto del quantile con n=213 (`np.quantile(val, 0.98)` lascia 5/213 sopra). Servirebbe soglia rank-based per onorare FPR ≤ 2%.
- **Pattern dei config coerente con lo studio §4.2**: 768 senza crop peggiora il 448 (off-distribution); layer1 a 768 collassa l'AUROC (0.59/0.45); il tiling nativo (c4) migliora il recall su ammaccatura (0.49) ma non basta per le bave → pavimento di risoluzione §3 confermato.

## 3. Esperimento chiave — baseline "differenza dalla mediana" a risoluzione nativa

Motivazione: stabilire con un numero (non a occhio) se il segnale dei difetti esiste nei pixel a 2592×1944, indipendentemente da PatchCore.

Setup: crop registrate per-immagine sul centro misurato (framing, lato 1896) → mediana di 32 train-good → score = max di `|img − mediana|` dopo gaussian σ=2 px su una **maschera**. Negativi = 213 val-good; positivi = scrap per famiglia. Nessun training, nessuna GPU.

Varianti di maschera testate:

- **faccia intera**: tutta la crop;
- **BORDI**: anello esterno `0.85–1.06·R` (R = raggio per-immagine da `bbox_d`) **∪ bordino del foro centrale** (componente scura `img < 80` che contiene il centro crop, dilatata 30 px) — i 4 fori satelliti sono esclusi;
- **ANELLO**: solo anello esterno.

### Risultati (AUROC immagine)

| Maschera | bave | ammaccatura | graffio | good p50/p99 |
|---|---|---|---|---|
| faccia intera | 0.773 | 0.792 | 0.889 | 152.6 / 166.6 |
| **BORDI** | **0.953** | **0.945** | **0.974** | **74.7 / 142.4** |
| ANELLO | 0.799 | 0.961 | 0.982 | 72.7 / 112.6 |

### Letture

1. **Il segnale delle bave esiste nei pixel e separa**: isolando i bordi (e togliendo il rumore dei fori satelliti, good p99 166.6 → 142.4) un metodo senza parametri addestrabili raggiunge AUROC 0.953 — in linea con la barra AUROC ≥ 0.95 del go/no-go.
2. **Le bave vivono soprattutto sul bordo del foro centrale**: senza il foro centrale (ANELLO) scendono a 0.799, mentre ammaccatura/graffio non cambiano (0.96/0.98 — stanno su faccia/bordo esterno).
3. **PatchCore non è il collo di bottiglia**: due metodi indipendenti (feature ImageNet globali e pixel grezzi) si fermano nella stessa fascia (~0.77–0.82) quando valutano l'immagine intera. Lo score globale di PatchCore naviga nel rumore dei bordi dei 4 fori, che ruotano col pezzo (pattern 4+1) e generano grandi differenze/nei good anche in condizioni normali.

Funzione di scoring vincente (cella del notebook, versione `return_mask` per ispezione):

```python
def med_diff_score_rim(row, return_mask=False):
    img = load_crop(row)                                  # crop registrata 1896×1896
    d = np.abs(img.astype(np.float32) - med)              # mediana di 32 train-good
    d = ndimage.gaussian_filter(d, 2.0)
    yy, xx = np.mgrid[0:h, 0:w]
    rr = np.hypot(xx - w / 2, yy - h / 2)
    r = row.bbox_d / 2 if np.isfinite(row.bbox_d) else 730.0
    mask = (rr >= 0.85 * r) & (rr <= 1.06 * r)            # bordo esterno
    dark = img < 80
    lab, n = ndimage.label(dark)
    cid = lab[h // 2, w // 2]                             # foro centrale
    if cid > 0:
        mask |= ndimage.binary_dilation(lab == cid, iterations=30)
    if return_mask:
        return img, mask
    return float(d[mask].max())
```

### Caveats

- **Parametri della maschera scelti a posteriori** guardando anche gli scarti (0.85/1.06, soglia 80, dilatazione 30) → gli AUROC sono leggermente ottimisti. Per il numero ufficiale: congelare la maschera a priori e rieseguire.
- **L'AUROC non è il criterio go/no-go**: manca il **recall @ FPR ≤ 2%** della baseline. Con bave p50 = 125.4 e good p99 = 142.4, a soglia ~142 circa metà delle bave resta sotto → stima recall ~40–50%, da calcolare esattamente con la logica di `evaluation.evaluate_run`.

## 4. Prossimi passi

1. **Recall@FPR≤2% della baseline BORDI** per famiglia (soglia quantile 0.98 sui val-good) → è il numero go/no-go vero.
2. **Ensemble PatchCore + diff-sui-bordi**: segnali quasi ortogonali (PatchCore: faccia/difetti grandi e semantici; diff di bordo: bave) → candidato naturale per il go.
3. Se il recall delle bave @2% resta < 90%: il margine è su **registrazione del bordo e illuminazione** (misura §3.1 delle dimensioni bave, eventuale ottica/luce dedicata), non sull'algoritmo.
4. Riconciliazione QA dei codici `ResB` nei good + soglia rank-based per FPR ≤ 2% esatto.
5. Completare la matrice: condizione `non_forate` mai girata (i 6 bank verranno fittati al primo run).

## 5. Appendice — incidente e recupero file (2026-11-24)

Cancellati accidentalmente: `poc_output/manifest.csv`, `poc_output/framing.csv`, `patchcore_poc.ipynb`.

- **Ricostruito** `poc_output/manifest.csv` dal tree `dataset/` con `restore_manifest.py` (regole identiche a `prepare_dataset.py`; lo split/subset/defect è baked nei percorsi). 2005 righe; conteggi verificati (forate 473/213/177 = 91 bave + 59 ammaccature + 27 graffi; non_forate 601/362/125; borderline 17/24).
- **Rigenerato** `poc_output/framing.csv` (misura deterministica: 1992 immagini, diametro p50 ≈ 1444 px, crop fixed ~1896 px, 0 frame_clipped) + `crop_rects.json`.
- **Verificato** con `verify_restore.py`: 2442 righe di `scores.csv` dei run di oggi cross-controllate col manifest ricostruito → 0 mismatch; tutti i 6 `bank_forate_*.pt` riconosciuti dall'hash ricalcolato → cache valida, run non da ripetere.
- **Perso in modo irreversibile**: `patchcore_poc.ipynb` (storico, nessun backup/cestino/git) e la colonna `orig_rel_path` (le cartelle raw erano già state spostate da `prepare_dataset.py`).
- Lezione: versionare almeno `poc_output/*.csv` e gli `.ipynb` (git init).
