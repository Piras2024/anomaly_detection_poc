"""Esperimenti notturni best effort: un run alla volta, VRAM liberata dopo
ogni run, nessun nuovo run dopo DEADLINE. Log in poc_output/night_<ts>.log,
riepilogo in poc_output/night_<ts>_summary.csv.

Uso (dalla root del repo, dentro tmux):
    python night_run.py                  # forate, poi non_forate
    python night_run.py non_forate       # solo le condizioni indicate, in ordine
    python night_run.py forate:G         # solo il blocco G di forate (day run)
    python night_run.py forate:H         # solo il blocco fattoriale di forate

Importabile senza effetti collaterali: il parsing di argv, la lettura del
manifest, il loop dei run e il riepilogo vivono in main() (stesso contratto
di scoring.py e patchcore.py — i nomi notturni e i path restano a livello di
modulo perché senza I/O).
"""
import dataclasses, gc, json, sys, time, traceback
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
import torch

import evaluation
import framing
import runner
from runner import PocConfig

# non_forate non ha fori di riferimento per la rotazione: lì le entry con rotation saltano
NO_ROTATION = {"non_forate"}

ROOT = runner.find_root()
OUT = ROOT / "poc_output"
RUNS_DIR = OUT / "runs"
BANKS_DIR = OUT / "banks"

POC = PocConfig(crop_margin_px=120)

L23, L12 = ("layer2", "layer3"), ("layer1", "layer2")
def g(name, size, layers=L23, rotation=False):
    return {"name": name, "input_size": size, "layers": layers,
            "crop": True, "rotation": rotation, "tiling": False}

CORE = [g("c5", 448), g("c6", 768, L12), g("c4g1024", 1024)]
BASE = POC

def seq(size, epochs=5, **kw):
    return dataclasses.replace(BASE, coreset_size=size, coreset_epochs=epochs, **kw)

PLAN = [
    # B — sweep dimensione del bank sequential (16k: matrice ~1.07 GB)
    ("B seq4k",           seq(4096),      CORE),
    ("B seq8k",           seq(8192),      CORE),
    ("B seq16k",          seq(16384),     CORE),
    # C — convergenza, primo gradino
    ("C seq8k e10",       seq(8192, 10),  [g("c5", 448), g("c4g1024", 1024)]),
    # D — risoluzione / difetti piccoli (c4g1696 e5 = riferimento per il blocco F)
    ("D seq8k hi-res",    seq(8192),      [g("c4g1696", 1696), g("c6g1024", 1024, L12)]),
    # E — smoothing: solo scoring, riusa i bank del blocco B seq8k
    ("E seq8k sigma2",    seq(8192, score_sigma=2.0), CORE),
    # G — punteggi robusti al rumore (pooling della mappa, solo rescoring):
    # i tre pool robusti sulle config campionesse delle due condizioni; stesse
    # recipe del blocco B, quindi bank in cache e si paga solo il rescoring
    ("G seq4k topk100",   seq(4096, score_pool="topk", score_topk=100), [g("c6", 768, L12)]),
    ("G seq4k toppct",    seq(4096, score_pool="toppct"),               [g("c6", 768, L12)]),
    ("G seq4k reweight",  seq(4096, score_pool="reweight"),             [g("c6", 768, L12)]),
    ("G seq8k topk100",   seq(8192, score_pool="topk", score_topk=100), [g("c4g1024", 1024)]),
    ("G seq8k toppct",    seq(8192, score_pool="toppct"),               [g("c4g1024", 1024)]),
    ("G seq8k reweight",  seq(8192, score_pool="reweight"),             [g("c4g1024", 1024)]),
    # F — epoche alte a risoluzione massima (early stop se un'epoca non sostituisce nulla); in fondo perché lunghi
    ("F seq8k e20 1696",  seq(8192, 20),  [g("c4g1696", 1696)]),
    ("F seq8k e50 1696",  seq(8192, 50),  [g("c4g1696", 1696)]),
    ("F seq16k e50 1696", seq(16384, 50), [g("c4g1696", 1696)]),
]

# ---- matrice fattoriale (spec "Experiment matrix") --------------------------
# {training-set: baseline | gray-split} × {augmentation: none | geo | geo_photo}
# per condizione, ai knob congelati dei gemelli (sequential 8192×5, nessuno
# sweep). Le celle none-baseline sono i gemelli notturni esistenti (forate c6,
# non_forate c4g1024), riusati come controllo e mai ri-girati; i 5 bracci nuovi
# per condizione vivono in factorial_plan() perché i design sono il design del
# gemello di quella condizione (le entry del piano statico non sanno la
# condizione). Un aug_seed di studio fisso alimenta tutti i bracci augmentati.
AUG_SEED = 42

# le tre policy knob della matrice e del flip: un solo nome, così il study
# dict del verdetto e la lista chiavi del riepilogo citano la stessa tripla
POLICY_KNOBS = ("augmentation", "aug_seed", "gray_split")

TWIN = {"forate": g("c6", 768, L12), "non_forate": g("c4g1024", 1024)}

# suffisso label, augmentation, gray_split, suffisso config, suffisso controllo:
# ogni braccio augmentato è giudicato contro il none col suo stesso training set
# (il gemello per i bracci baseline, il braccio gray none per i gray-split)
FACTORIAL_ARMS = (
    ("geo",            "geo",       "none", "geo",          ""),
    ("geo_photo",      "geo_photo", "none", "geophoto",     ""),
    ("gray none",      "none",      "tag",  "gray",         ""),
    ("gray geo",       "geo",       "tag",  "graygeo",      "gray"),
    ("gray geo_photo", "geo_photo", "tag",  "graygeophoto", "gray"),
)

FACTORIAL_BLOCK = "H"


def factorial_plan(condition):
    """I 5 bracci fattoriali nuovi di una condizione, come entry (label, poc,
    design) in ordine di piano: {baseline | gray-split} × {geo | geo_photo}
    più il braccio gray none. I poc sono i knob congelati dei gemelli
    (seq 8192×5) con la sola policy del braccio (augmentation/aug_seed/
    gray_split); i design sono il design del gemello della condizione,
    rinominato per braccio (il gemello stesso è il controllo riusato, mai
    ri-girato). Una condizione senza gemello esce con errore: la matrice è
    definita solo per le condizioni dello studio."""
    if condition not in TWIN:
        raise SystemExit(f"condizione {condition!r} senza gemello notturno: la matrice "
                         f"fattoriale è definita per {', '.join(sorted(TWIN))}")
    twin = TWIN[condition]
    entries = []
    for label_suffix, augmentation, gray_split, suffix, _ in FACTORIAL_ARMS:
        study = {"augmentation": augmentation, "gray_split": gray_split}
        if augmentation != "none":
            study["aug_seed"] = AUG_SEED
        entries.append((f"{FACTORIAL_BLOCK} {label_suffix}", seq(8192, **study),
                        [{**twin, "name": twin["name"] + suffix}]))
    return entries


def factorial_controls(condition):
    """{config del braccio: config del controllo} per i bracci fattoriali di
    una condizione: ogni braccio augmentato è giudicato contro il none col
    suo stesso training set (il gemello riusato per i bracci baseline, il
    braccio gray none per i gray-split); il braccio gray none contro il
    gemello. Knob di fit identici per costruzione (frozen 8192×5)."""
    name = TWIN[condition]["name"]
    return {name + suffix: name + control_suffix
            for _, _, _, suffix, control_suffix in FACTORIAL_ARMS}


def run_metrics(condition, config, runs_dir=None):
    """metrics.json di una run (condition, config), leta dalla sua run dir più
    recente sotto runs_dir (RUNS_DIR di notte di default, read-only). Da qui
    arrivano le metriche dei bracci e dei loro controlli per il verdetto di
    condizione. Attenzione: vince la run dir più recente — per i gemelli le
    run di rescoring del blocco G condividono il nome config, quindi se
    l'ultima è una variante di rescoring serve la run coi knob di studio."""
    d = evaluation.latest_run_dir(RUNS_DIR if runs_dir is None else Path(runs_dir),
                                  condition, config)
    with open(d / "metrics.json") as f:
        return json.load(f)


def condition_verdict(condition, metrics_by_config):
    """Verdetto di accettazione per condizione (spec "Acceptance and default
    flip"): ogni braccio fattoriale è giudicato contro il suo controllo
    same-training-set (factorial_controls) con evaluation.acceptance_verdict,
    in ordine di piano, e ogni verdetto porta i policy knob del braccio
    (augmentation/aug_seed/gray_split) così che il flip di default sia a un
    passo; più il vincitore di condizione — il primo braccio passato, o None
    quando nessuno passa (i bracci falliti non cambiano nulla).
    metrics_by_config mappa nome config -> dict metrics.json per i bracci e i
    loro controlli; mancare uno alza con errore esplicito."""
    controls = factorial_controls(condition)
    needed = ({design[0]["name"] for _, _, design in factorial_plan(condition)}
              | set(controls.values()))
    missing = sorted(needed - set(metrics_by_config))
    if missing:
        raise ValueError(f"mancano le metrics di run per {condition}: "
                         f"{', '.join(missing)}")
    verdicts = {}
    for label, poc, design in factorial_plan(condition):
        arm_cfg = design[0]["name"]
        verdicts[label] = {"study": {k: getattr(poc, k) for k in POLICY_KNOBS},
                           **evaluation.acceptance_verdict(metrics_by_config[arm_cfg],
                                                           metrics_by_config[controls[arm_cfg]])}
    return {"condition": condition, "verdicts": verdicts,
            "winner": evaluation.condition_winner(verdicts)}


def condition_verdict_from_runs(condition, runs_dir=None):
    """condition_verdict alimentato dalle run su disco: l'ultimo metrics.json
    di ogni braccio e controllo fattoriale sotto runs_dir (RUNS_DIR di notte
    di default). Le metriche del gemello vengono dalla sua run notturna
    riusata — la matrice non la ri-gira mai. Un metrics.json che predata lo
    schema delle code (il gemello riusato di una notte precedente) non è
    giudicabile: l'errore nomina quale run manca di quali chiavi e il rimedio
    (ri-girare quel controllo una volta nella matrice), così che la notte lo
    riporti a voce alta e passi oltre invece di predicare su numeri assenti."""
    controls = factorial_controls(condition)
    configs = set(controls) | set(controls.values())
    metrics_by_config = {c: run_metrics(condition, c, runs_dir) for c in sorted(configs)}
    stale = {c: [k for k in evaluation.ACCEPTANCE_TAILS if k not in m]
             for c, m in metrics_by_config.items()}
    stale = {c: keys for c, keys in stale.items() if keys}
    if stale:
        detail = "; ".join(f"{c} lacks {', '.join(keys)}"
                           for c, keys in sorted(stale.items()))
        raise ValueError(f"{condition}: metrics.json predates the tail schema — {detail}. "
                         "Remedy: re-run that control once in the matrix "
                         f"({tag(condition, FACTORIAL_BLOCK)} re-runs the arms; the twin "
                         "control needs one fresh run of its own)")
    return condition_verdict(condition, metrics_by_config)


def flip_config(verdict, base=None):
    """Un passo dal verdetto (spec "Acceptance and default flip"):
    augmentation/aug_seed/gray_split del braccio vincente diventano i default
    di studio della condizione, sulla configurazione di notte — un braccio
    passato atterra senza migrazione separata. Nessun vincitore (tutti i
    bracci falliti) non cambia nulla: torna la configurazione di base."""
    base = BASE if base is None else base
    winner = verdict["winner"]
    if winner is None:
        return base
    return dataclasses.replace(base, **verdict["verdicts"][winner]["study"])


def format_flip(condition, verdict):
    """Riga di log che riporta il flip nell'output della notte: quale braccio
    (se ce n'è uno) è passato e i tre policy knob girati, o che i default
    restano dove sono."""
    winner = verdict["winner"]
    if winner is None:
        return f"{condition}: no passing arm — study defaults unchanged"
    study = verdict["verdicts"][winner]["study"]
    return (f"{condition}: {winner} accepted — default recipe flipped to "
            f"augmentation={study['augmentation']!r}, aug_seed={study['aug_seed']}, "
            f"gray_split={study['gray_split']!r}")

# story 29 — il flip di default atterra senza migrazione separata: le tre
# policy knob del braccio vincente diventano l'override di studio della
# condizione, persistiti in JSON accanto agli output notturni (l'ultima run
# vincente sostituisce quella salvata) e applicati dall'assembly della notte
# sopra i default del codice per le run di studio della condizione. I bracci
# fattoriali (blocco H) mantengono le proprie policy: sono l'esperimento
# giudicato, non la configurazione governata dal flip.
FLIP_PATH = OUT / "study_flips.json"


def load_flips(path=None):
    """Gli override di studio persistiti per condizione ({condizione: {arm,
    night, study}}), l'ultima run vincente per costruzione; {} se nessun flip
    è mai atterrato. Sola lettura."""
    path = Path(FLIP_PATH if path is None else path)
    if not path.exists():
        return {}
    with open(path) as f:
        return json.load(f)


def persist_flip(condition, verdict, path=None):
    """Un passo oltre format_flip (spec story 29): le policy knob del braccio
    vincente diventano l'override di studio della condizione, persistiti nel
    file dei flip. Nessun braccio passato non cambia nulla — né scrive, né
    revierte un flip precedente; una run vincente più recente sostituisce
    quella salvata. Torna il path scritto, o None quando non c'è nulla da
    persistere."""
    winner = verdict["winner"]
    if winner is None:
        return None
    path = Path(FLIP_PATH if path is None else path)
    flips = load_flips(path)
    flips[condition] = {"arm": winner, "night": NIGHT,
                        "study": dict(verdict["verdicts"][winner]["study"])}
    with open(path, "w") as f:
        json.dump(flips, f, indent=2, sort_keys=True)
    return path


def apply_flip(poc, condition, flips=None):
    """La PocConfig di notte di una entry con il flip persistito della
    condizione applicato sopra i default del codice: le tre policy knob del
    braccio vincente sostituiscono quelle della entry, tutto il resto resta.
    Nessun flip salvato per la condizione -> la poc passa indenne. Un override
    che porti una chiave ritirata (FPS) fallisce a voce alta attraverso
    runner.check_study_keys, prima di qualsiasi run dir."""
    flip = (load_flips() if flips is None else flips).get(condition)
    if not flip:
        return poc
    study = flip["study"]
    runner.check_study_keys(study)
    return dataclasses.replace(poc, **study)


def format_applied_flip(condition, flip):
    """Riga di log che riporta il flip appena applicato dall'assembly: quale
    braccio ha atterrato, da quale notte, e le tre policy knob ora governate
    dalle run di studio della condizione."""
    study = flip["study"]
    return (f"{condition}: persisted flip applied ({flip['arm']}, night {flip['night']}) — "
            f"augmentation={study['augmentation']!r}, aug_seed={study['aug_seed']}, "
            f"gray_split={study['gray_split']!r}")

# nessun nuovo esperimento parte dopo quest'ora (quello in corso finisce)
DEADLINE = (datetime.now() + timedelta(days=1)).replace(hour=8, minute=45, second=0, microsecond=0)


def parse_conditions(args):
    """['forate:G', 'non_forate'] -> [('forate', 'G'), ('non_forate', None)], in
    ordine; una condizione nuda seleziona tutto il piano, `condizione:blocco`
    solo le entry del blocco etichettato. Argomenti malformati escono con errore."""
    parsed = []
    for arg in args:
        cond, sep, block = arg.partition(":")
        if not cond or (sep and (not block or ":" in block)):
            raise SystemExit(f"argomento non valido: {arg!r} (uso: condizione[:blocco], es. forate:G)")
        parsed.append((cond, block or None))
    return parsed


def block_of(label):
    """Blocco di una label del piano: la prima parola ('G seq4k topk100' -> 'G')."""
    return label.split(" ", 1)[0]


def select_plan(plan, block, condition=None):
    """Entry del piano per gli argomenti di una condizione: block None = tutto
    il piano (come oggi), altrimenti solo le entry del blocco, in ordine di
    piano. Un blocco senza entry esce con errore invece di girare a vuoto.
    Il blocco fattoriale non sta nel piano statico: le sue entry sono per
    condizione (i design sono il design del gemello), quindi select_plan le
    costruisce con factorial_plan(condition) — block None con condizione
    appende i bracci fattoriali della condizione in coda."""
    if block == FACTORIAL_BLOCK:
        if condition is None:
            raise SystemExit(f"il blocco {FACTORIAL_BLOCK} è per condizione: "
                             f"usa 'condizione:{FACTORIAL_BLOCK}' (es. forate:{FACTORIAL_BLOCK})")
        return factorial_plan(condition)
    if block is None:
        return list(plan) + (factorial_plan(condition) if condition is not None else [])
    entries = [item for item in plan if block_of(item[0]) == block]
    if not entries:
        blocks = list(dict.fromkeys(block_of(item[0]) for item in plan))
        raise SystemExit(f"blocco {block!r} non presente nel piano (blocchi: {', '.join(blocks)})")
    return entries


def tag(cond, block):
    """Scrittura CLI di una condizione in coda: 'cond' o 'cond:block'."""
    return cond if block is None else cond + ":" + block


def free_vram():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


NIGHT = time.strftime("%Y%m%d_%H%M%S")
LOG = OUT / f"night_{NIGHT}.log"


def log(line):
    print(line, flush=True)
    with open(LOG, "a") as f:
        f.write(line + "\n")


def main():
    # condizioni in coda, dall'argomento (es. forate:G per il day run): forate
    # prima, poi non_forate. Il parsing vive qui dentro, non all'import.
    conditions = parse_conditions(sys.argv[1:]) or [("forate", None), ("non_forate", None)]
    manifest = pd.read_csv(OUT / "manifest.csv", keep_default_na=False)
    manifest["in_poc"] = manifest.in_poc.astype(str).str.lower() == "true"
    manifest, crop_rects = framing.ensure(
        manifest, ROOT, out_csv=OUT / "framing.csv", force_remeasure=False,
        crop_margin_px=POC.crop_margin_px, crop_mode=POC.crop_mode)
    runner.set_seed(42)
    sel = [tag(c, b) for c, b in conditions]
    log(f"night {NIGHT} | conditions {sel} | deadline {DEADLINE:%Y-%m-%d %H:%M}")
    for cond, block in conditions:
        log(f"{time.strftime('%H:%M:%S')} | ===== {tag(cond, block)} =====")
        flips = load_flips()
        if cond in flips and block != FACTORIAL_BLOCK:
            log(f"{time.strftime('%H:%M:%S')} | " + format_applied_flip(cond, flips[cond]))
        for label, poc, design in select_plan(PLAN, block, cond):
            # il flip governa le run di studio (blocchi statici); i bracci
            # fattoriali (blocco H) mantengono le proprie policy
            study_poc = (poc if block_of(label) == FACTORIAL_BLOCK
                         else apply_flip(poc, cond, flips))
            for entry in design:
                head = f"{time.strftime('%H:%M:%S')} | {cond} | {label} | {entry['name']}"
                if datetime.now() >= DEADLINE:
                    log(f"{head} | SKIPPED (deadline)")
                    continue
                if entry.get("rotation") and cond in NO_ROTATION:
                    log(f"{head} | SKIPPED (no rotation reference)")
                    continue
                t0, status = time.time(), "ok"
                try:
                    runner.run_design([entry], cond, manifest, crop_rects,
                                      root=ROOT, banks_dir=BANKS_DIR, poc=study_poc, force_refit=False)
                except Exception:
                    status = "FAILED\n" + traceback.format_exc()
                # fuori dall'except: il traceback (e i tensori nei suoi frame) è già rilasciato
                free_vram()
                resid = torch.cuda.memory_allocated() / 2**30 if torch.cuda.is_available() else 0
                log(f"{time.strftime('%H:%M:%S')} | {cond} | {label} | {entry['name']} | "
                    f"{time.time()-t0:.0f}s | vram residua {resid:.2f} GB | {status}")

        # verdetto di accettazione + flip di default per i bracci fattoriali
        # (spec "Acceptance and default flip"): un passo dal verdetto, con il
        # flip riportato nell'output della notte. Una notte incompleta (deadline
        # o run fallite) non ha il verdetto: lo segnala e va avanti.
        if block in (None, FACTORIAL_BLOCK):
            try:
                verdict = condition_verdict_from_runs(cond)
            except Exception as err:
                # la notte continua, ma la causa va a voce alta: quale run o
                # controllo manca di quali chiavi, il rimedio, o la run dir
                # assente — non un "unavailable" nudo da scavi nel traceback
                log(f"{cond}: factorial verdict unavailable — {err}\n"
                    + traceback.format_exc())
                continue
            log(f"{time.strftime('%H:%M:%S')} | " + format_flip(cond, verdict))
            flip_path = persist_flip(cond, verdict)
            if flip_path is not None:
                log(f"{cond}: flip persisted -> {flip_path.name}")

    # riepilogo a fine notte
    df = evaluation.summary_table(RUNS_DIR)
    if len(df):
        df = df[df.run >= NIGHT].reset_index(drop=True)
        extra = [{k: json.load(open(RUNS_DIR / r / "config.json"))["poc"][k]
                  for k in ("coreset_size", "coreset_epochs", *POLICY_KNOBS,
                            "score_sigma", "score_pool", "score_topk", "score_toppct")}
                 for r in df.run]
        df = pd.concat([df, pd.DataFrame(extra)], axis=1)
    df.to_csv(OUT / f"night_{NIGHT}_summary.csv", index=False)
    log(f"{time.strftime('%H:%M:%S')} | fine | summary -> night_{NIGHT}_summary.csv")


if __name__ == "__main__":
    main()
