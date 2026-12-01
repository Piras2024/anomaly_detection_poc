# 01: `backbone_ab.ipynb` — A/B resnext50_32x4d vs wide_resnet50_2

**Status:** ready-for-agent

**What to build:** notebook nuovo `backbone_ab.ipynb` come da spec
`.scratch/backbone-ab/spec.md`: 4 fit resnext (`c6rx` 768/L12 max+toppct,
`c4g1696rx` 1696/L23 max, `c4g1024rx` 1024/L23 max su entrambe le condizioni),
backbone veicolato solo dal campo study-level via `dataclasses.replace`,
controlli WRN letti dalle CSV delle notti (era crop-120, escluse le righe
20261126/27), tabella A/B finale + `poc_output/backbone_ab_summary.csv`,
fit sequenziali fail-continue con log per run. Zero modifiche ai moduli flat.

**Blocked by:** nessuno.

- [ ] Setup e knob in testa (stile `patchcore_regionale`: `%autoreload 2`, import dai moduli flat, `runner.set_seed(42)`, manifest)
- [ ] 4 fit resnext riusabili da cache, ogni bank valido sull'expected_meta (`backbone == "resnext50_32x4d"`)
- [ ] Log per run con esito e timing; OOM a 1696 logga e continua
- [ ] Righe controllo WRN lette dalle CSV notturne e verificate sui valori di spec (0.9603/0.8998/0.9455/0.9062/0.7949)
- [ ] Controllo di coerenza: ogni riga resnext coincide col `metrics.json` della sua run dir
- [ ] Tabella A/B finale (4 config × 2 backbone, pooling inline) con AUROC, F1, recall per famiglia, FPR
- [ ] `poc_output/backbone_ab_summary.csv` scritto; night summary e bank WRN intoccate
- [ ] Criterio di adozione riportato nel notebook (§Criterio della spec) e verdict leggibile a colpo d'occhio
- [ ] Gira sulla macchina GPU senza modificare i moduli esistenti
