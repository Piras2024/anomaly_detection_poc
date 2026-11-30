"""Esperimenti notturni best effort: un run alla volta, VRAM liberata dopo
ogni run. Log in poc_output/night_<ts>.log,
riepilogo in poc_output/night_<ts>_summary.csv.

Uso (dalla root del repo, dentro tmux):
    python night_run.py                  # forate, poi non_forate
    python night_run.py non_forate       # solo le condizioni indicate, in ordine
    python night_run.py forate:G         # solo il blocco G di forate (day run)
    python night_run.py forate:H         # solo la matrice fattoriale di forate
    python night_run.py forate:I         # la stessa matrice riescorata toppct
    python night_run.py merged:M         # lo sweep sulla pseudo-condizione merged

Importabile senza effetti collaterali: il parsing di argv, la lettura del
manifest, il loop dei run e il riepilogo vivono in main() (stesso contratto
di scoring.py e patchcore.py — i nomi notturni e i path restano a livello di
modulo perché senza I/O).
"""
import dataclasses, gc, json, sys, time, traceback
from pathlib import Path

import pandas as pd
import torch

import evaluation
import framing
import intake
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
L123 = ("layer1", "layer2", "layer3")
def g(name, size, layers=L23, rotation=False):
    return {"name": name, "input_size": size, "layers": layers,
            "crop": True, "rotation": rotation, "tiling": False}

CORE = [g("c5", 448), g("c6", 768, L12), g("c4g1024", 1024)]
BASE = POC

def seq(size, epochs=5, **kw):
    return dataclasses.replace(BASE, coreset_size=size, coreset_epochs=epochs, **kw)

PLAN = [
    # B — sweep dimensione del bank sequential
    ("B seq4k",           seq(4096),      CORE),
    ("B seq8k",           seq(8192),      CORE),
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
    # K — tutti i layer del backbone insieme (1+2+3): la vista completa del
    # backbone sui gemelli di notte e sull'hi-res. VRAM a 1696: ~+0.5-1.2 GB
    # sul peak di estrazione (L12/L23@1696 girano gia'); se OOM il run logga
    # e la notte continua. Il 768 legge il delta layer sul gemello forate,
    # il 1696 quello sull'hi-res che vince su non_forate
    ("K L123 768",        seq(8192),                      [g("c6L123", 768, L123)]),
    ("K L123 768 toppct", seq(8192, score_pool="toppct"), [g("c6L123", 768, L123)]),
    ("K L123 1696",       seq(8192),                      [g("c4g1696L123", 1696, L123)]),
    # R — varianza del fit sul leader forate: stessa ricetta c6, bank freschi
    # in namespace dedicato (c6var0-2 — i bank di c6 restano intoccati).
    # max e toppct sullo stesso bank danno il delta toppct per bank: il dato
    # dietro lo 0.9603 del leader (i bank esistenti mostrano +0.037/+0.045/
    # +0.060 costanti, max stabile 0.87-0.90)
    ("R var0 max",    seq(8192),                      [g("c6var0", 768, L12)]),
    ("R var0 toppct", seq(8192, score_pool="toppct"), [g("c6var0", 768, L12)]),
    ("R var1 max",    seq(8192),                      [g("c6var1", 768, L12)]),
    ("R var1 toppct", seq(8192, score_pool="toppct"), [g("c6var1", 768, L12)]),
    ("R var2 max",    seq(8192),                      [g("c6var2", 768, L12)]),
    ("R var2 toppct", seq(8192, score_pool="toppct"), [g("c6var2", 768, L12)]),
    # ritirati: B seq16k (matrice ~1.07 GB, nessun guadagno visto su 8k) e il
    # blocco F (e20/e50 a 1696 — la direzione hi-res è già sotto c6 a e5 con
    # ~7x latenza; epoche alte la allungano senza promettere)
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
FACTORIAL_TOPPCT_BLOCK = "I"
FACTORIAL_9NN_BLOCK = "J"


def factorial_plan(condition, score_pool=None, patch_num_neighbors=None):
    """I 5 bracci fattoriali nuovi di una condizione, come entry (label, poc,
    design) in ordine di piano: {baseline | gray-split} × {geo | geo_photo}
    più il braccio gray none. I poc sono i knob congelati dei gemelli
    (seq 8192×5) con la sola policy del braccio (augmentation/aug_seed/
    gray_split); i design sono il design del gemello della condizione,
    rinominato per braccio (il gemello stesso è il controllo riusato, mai
    ri-girato). Una condizione senza gemello esce con errore: la matrice è
    definita solo per le condizioni dello studio. Con score_pool (e/o
    patch_num_neighbors) la matrice porta anche quella vista di scoring —
    stessi design e recipe dei bracci H, quindi bank in cache e si paga solo
    il rescoring (precedente del blocco G): I = toppct a patch 1-NN, J =
    toppct a patch 9-NN (anomalib m=9)."""
    if condition not in TWIN:
        raise SystemExit(f"condizione {condition!r} senza gemello notturno: la matrice "
                         f"fattoriale è definita per {', '.join(sorted(TWIN))}")
    twin = TWIN[condition]
    tails, pool_knobs = [], {}
    if score_pool is not None:
        pool_knobs["score_pool"] = score_pool
        tails.append("toppct")
    if patch_num_neighbors is not None:
        pool_knobs["patch_num_neighbors"] = patch_num_neighbors
        if patch_num_neighbors != 1:
            tails.append(f"{patch_num_neighbors}nn")
    block = (FACTORIAL_BLOCK if score_pool is None and patch_num_neighbors is None
             else FACTORIAL_TOPPCT_BLOCK if patch_num_neighbors is None
             else FACTORIAL_9NN_BLOCK)
    tail = (" " + "+".join(tails)) if tails else ""
    entries = []
    for label_suffix, augmentation, gray_split, suffix, _ in FACTORIAL_ARMS:
        study = {"augmentation": augmentation, "gray_split": gray_split}
        if augmentation != "none":
            study["aug_seed"] = AUG_SEED
        entries.append((f"{block} {label_suffix}{tail}", seq(8192, **study, **pool_knobs),
                        [{**twin, "name": twin["name"] + suffix}]))
    return entries


def _factorial_rescore_plan(condition, block, tail, **pool_knobs):
    """Le entry di rescoring fattoriale di una vista di scoring: i 5 bracci
    (via factorial_plan) più una entry per il controllo riusato (il gemello,
    stesso nome e recipe), così che braccio e controllo siano comparabili
    anche alla vista. Il verdetto di accettazione e il flip restano sullo
    scoring di studio (max, i knob congelati della spec): i blocchi di
    rescoring portano i numeri, non il giudizio."""
    twin = TWIN[condition]
    control_entry = (f"{block} control {tail}", seq(8192, **pool_knobs), [dict(twin)])
    return factorial_plan(condition, **pool_knobs) + [control_entry]


def factorial_toppct_plan(condition):
    """Il blocco I di una condizione: la matrice fattoriale giudicata anche
    sotto scoring toppct (patch 1-NN)."""
    return _factorial_rescore_plan(condition, FACTORIAL_TOPPCT_BLOCK, "toppct",
                                   score_pool="toppct")


def factorial_9nn_plan(condition):
    """Il blocco J di una condizione: la matrice fattoriale sotto toppct +
    patch 9-NN (la media sulle 9 distanze più vicine ammorza l'1-NN — il
    good col NN coincidenziale scende verso il proprio quartiere, lo scrap
    vero tiene; anomalib PatchCore m=9)."""
    return _factorial_rescore_plan(condition, FACTORIAL_9NN_BLOCK, "toppct+9nn",
                                   score_pool="toppct", patch_num_neighbors=9)


# ---- sweep merged (blocco M, pseudo-condizione derivata) --------------------
# il dataset merged non è una condizione del manifest: è il pseudo-dataset
# stratificato che intake.build_merged_manifest deriva (condition -> "merged",
# seed fisso). I knob della notte rispondono alla deriva del notebook (i repeat
# di merged_seq1024 variavano fra sessioni: qui un processo, un seed, fit
# deterministici) e toccano un knob per braccio: size, layers, risoluzione e
# la coppia aug di studio (geo, geo_photo) col seed di notte. Nessun gemello
# -> nessun verdetto fattoriale: il blocco M porta i numeri, il giudizio
# merged resta al notebook (merged_go_no_go contro le baseline per condizione).
MERGED_BLOCK = "M"
MERGED_SEED = 42


def merged_design(name, size, layers=L12):
    return {"name": name, "input_size": size, "layers": layers,
            "crop": True, "rotation": False, "tiling": False}


def merged_plan():
    """Le 6 entry del blocco M, (label, poc, design): il knob di riferimento
    (seq8k su merged_seq1024 a 1024/L12) più un braccio per factor — size
    (4k×e10, il campione del notebook), layers (L23, il default di studio che
    il merged non ha mai provato), risoluzione (1696, il go/no-go del
    notebook) e la coppia aug completa col seed di studio (geo e geo_photo,
    simmetrica all'H). Knob di fit congelati (crop margin di notte,
    sequential, no sweep di epoche oltre il braccio size)."""
    d1024 = "merged_seq1024"
    d1696 = "merged_seq1696"
    return [
        ("M seq4k e10",  seq(4096, 10), [merged_design(d1024, 1024)]),
        ("M seq8k",      seq(8192),    [merged_design(d1024, 1024)]),
        ("M seq8k L23",  seq(8192),    [merged_design("merged_seq1024L23", 1024, L23)]),
        ("M seq8k 1696", seq(8192),    [merged_design(d1696, 1696)]),
        ("M seq8k geo",  seq(8192, augmentation="geo", aug_seed=AUG_SEED),
                         [merged_design(d1024, 1024)]),
        ("M seq8k geo_photo", seq(8192, augmentation="geo_photo", aug_seed=AUG_SEED),
                         [merged_design(d1024, 1024)]),
        # i layer 1+2+3 insieme: il 1696 e' il tentativo (VRAM ~+1.2 GB sul
        # peak di merged_seq1696, che gira); il 1024 e' il fallback VRAM-safe.
        # In coda cosi' un OOM non ruba tempo ai bracci che girano per certo
        ("M seq8k L123",      seq(8192), [merged_design("merged_seq1696L123", 1696, L123)]),
        ("M seq8k L123 1024", seq(8192), [merged_design("merged_seq1024L123", 1024, L123)]),
    ]


def factorial_controls(condition):
    """{config del braccio: config del controllo} per i bracci fattoriali di
    una condizione: ogni braccio augmentato è giudicato contro il none col
    suo stesso training set (il gemello riusato per i bracci baseline, il
    braccio gray none per i gray-split); il braccio gray none contro il
    gemello. Knob di fit identici per costruzione (frozen 8192×5)."""
    name = TWIN[condition]["name"]
    return {name + suffix: name + control_suffix
            for _, _, _, suffix, control_suffix in FACTORIAL_ARMS}


def run_metrics(condition, config, runs_dir=None, score_pool="max",
                patch_num_neighbors=1):
    """metrics.json di una run (condition, config), leta dalla sua run dir più
    recente sotto runs_dir (RUNS_DIR di notte di default, read-only) tra quelle
    con la vista di scoring richiesta (pool + patch k-NN): il verdetto
    confronta sempre braccio e controllo alla stessa vista, e una run di
    rescoring più recente con lo stesso nome config ma altra pool o altro
    numero di vicini (i blocchi I/J della notte) non sostituisce mai la run
    max-pool 1-NN giudicata (le run senza config.json contano come i default
    di studio). Da qui arrivano le metriche dei bracci e dei loro controlli
    per il verdetto di condizione. Attenzione: vince la run dir più recente
    nella vista — per i gemelli le run di rescoring del blocco G condividono
    il nome config, quindi se l'ultima è una variante di rescoring serve la
    run coi knob di studio."""
    d = evaluation.latest_run_dir(RUNS_DIR if runs_dir is None else Path(runs_dir),
                                  condition, config, score_pool=score_pool,
                                  patch_num_neighbors=patch_num_neighbors)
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


def condition_verdict_from_runs(condition, runs_dir=None, score_pool="max",
                                patch_num_neighbors=1):
    """condition_verdict alimentato dalle run su disco: l'ultimo metrics.json
    di ogni braccio e controllo fattoriale sotto runs_dir (RUNS_DIR di notte
    di default) alla vista di scoring richiesta — max/1-NN per il verdetto di
    accettazione (default), toppct/1-NN per la lettura informativa del blocco
    I, toppct/9-NN per quella del blocco J. Le metriche del gemello vengono
    dalla sua run notturna riusata — la matrice non la ri-gira mai. Un
    metrics.json che predata lo schema delle code (il gemello riusato di una
    notte precedente) non è giudicabile: l'errore nomina quale run manca di
    quali chiavi e il rimedio (ri-girare quel controllo una volta nella
    matrice), così che la notte lo riporti a voce alta e passi oltre invece
    di predicare su numeri assenti."""
    controls = factorial_controls(condition)
    configs = set(controls) | set(controls.values())
    metrics_by_config = {c: run_metrics(condition, c, runs_dir, score_pool=score_pool,
                                        patch_num_neighbors=patch_num_neighbors)
                         for c in sorted(configs)}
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

# nessuna ora limite: la notte gira tutto il piano selezionato, un run alla volta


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
    I blocchi fattoriali non stanno nel piano statico: le loro entry sono per
    condizione (i design sono il design del gemello), quindi select_plan le
    costruisce con factorial_plan/factorial_toppct_plan/factorial_9nn_plan —
    block None con condizione appende i bracci fattoriali della condizione (H)
    e le loro viste di rescoring (I toppct, J toppct+9nn) in coda."""
    if block in (FACTORIAL_BLOCK, FACTORIAL_TOPPCT_BLOCK, FACTORIAL_9NN_BLOCK):
        if condition is None:
            raise SystemExit(f"il blocco {block} è per condizione: "
                             f"usa 'condizione:{block}' (es. forate:{block})")
        return (factorial_plan(condition) if block == FACTORIAL_BLOCK
                else factorial_toppct_plan(condition) if block == FACTORIAL_TOPPCT_BLOCK
                else factorial_9nn_plan(condition))
    if block == MERGED_BLOCK:
        # lo sweep merged gira solo sulla pseudo-condizione derivata: le design
        # sono merged_* e il manifest usato è quello ricostruito dal builder
        if condition != intake.MERGED_CONDITION:
            raise SystemExit(f"il blocco {MERGED_BLOCK} gira sulla pseudo-condizione "
                             f"{intake.MERGED_CONDITION!r}: usa "
                             f"{intake.MERGED_CONDITION}:{MERGED_BLOCK}")
        return merged_plan()
    if block is None:
        if condition is None:
            return list(plan)
        return (list(plan) + factorial_plan(condition)
                + factorial_toppct_plan(condition)
                + factorial_9nn_plan(condition))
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
    log(f"night {NIGHT} | conditions {sel}")
    for cond, block in conditions:
        log(f"{time.strftime('%H:%M:%S')} | ===== {tag(cond, block)} =====")
        flips = load_flips()
        if cond in flips and block not in (FACTORIAL_BLOCK, FACTORIAL_TOPPCT_BLOCK,
                                           FACTORIAL_9NN_BLOCK):
            log(f"{time.strftime('%H:%M:%S')} | " + format_applied_flip(cond, flips[cond]))
        # la pseudo-condizione merged usa il manifest derivato dal builder (le
        # righe mantengono le colonne di crop: stessi crop_rects del manifest
        # di notte); le condizioni del manifest passano indenne
        cond_manifest = (intake.build_merged_manifest(manifest, seed=MERGED_SEED)
                         if cond == intake.MERGED_CONDITION else manifest)
        for label, poc, design in select_plan(PLAN, block, cond):
            # il flip governa le run di studio (blocchi statici); i bracci
            # fattoriali (H) e le loro viste di rescoring (I, J) mantengono le
            # proprie policy: sono l'esperimento giudicato, non la
            # configurazione governata dal flip
            study_poc = (poc if block_of(label) in (FACTORIAL_BLOCK, FACTORIAL_TOPPCT_BLOCK,
                                                    FACTORIAL_9NN_BLOCK)
                         else apply_flip(poc, cond, flips))
            for entry in design:
                head = f"{time.strftime('%H:%M:%S')} | {cond} | {label} | {entry['name']}"
                if entry.get("rotation") and cond in NO_ROTATION:
                    log(f"{head} | SKIPPED (no rotation reference)")
                    continue
                t0, status = time.time(), "ok"
                try:
                    runner.run_design([entry], cond, cond_manifest, crop_rects,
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
        # flip riportato nell'output della notte. Una notte incompleta (run
        # fallite) non ha il verdetto: lo segnala e va avanti. Le letture
        # informative delle viste di rescoring (I toppct, J toppct+9nn)
        # affiancano la stessa matrice giudicata alle pool robuste — numeri,
        # non giudizio: il flip resta sullo scoring di studio della spec.
        if block in (None, FACTORIAL_BLOCK, FACTORIAL_TOPPCT_BLOCK, FACTORIAL_9NN_BLOCK):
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
            for view, knb in (("toppct", {"score_pool": "toppct"}),
                              ("toppct+9nn", {"score_pool": "toppct",
                                              "patch_num_neighbors": 9})):
                try:
                    alt = condition_verdict_from_runs(cond, **knb)
                except Exception as err:
                    log(f"{cond}: {view} verdict unavailable — {err}")
                    continue
                log(f"{time.strftime('%H:%M:%S')} | {view} verdict "
                    f"(informational, no flip): winner={alt['winner']}")

    # riepilogo a fine notte
    df = evaluation.summary_table(RUNS_DIR)
    if len(df):
        df = df[df.run >= NIGHT].reset_index(drop=True)
        extra = [{k: json.load(open(RUNS_DIR / r / "config.json"))["poc"][k]
                  for k in ("coreset_size", "coreset_epochs", *POLICY_KNOBS,
                            "prep_variant",
                            "score_sigma", "score_pool", "score_topk", "score_toppct",
                            "patch_num_neighbors")}
                 for r in df.run]
        df = pd.concat([df, pd.DataFrame(extra)], axis=1)
    df.to_csv(OUT / f"night_{NIGHT}_summary.csv", index=False)
    log(f"{time.strftime('%H:%M:%S')} | fine | summary -> night_{NIGHT}_summary.csv")


if __name__ == "__main__":
    main()
