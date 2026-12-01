#!/usr/bin/env python3
"""Ricostruisce poc_output/manifest.csv dal tree dataset/ (recupero post-cancellazione).

Regole identiche a prepare_dataset.py: lo split/subset/defect è baked nei
percorsi (train/good, validation/good, test/<defect>, borderline,
qa_excluded/<flag>/<cond>) e i campi strutturati (tray, pos, area, res_code,
scc, timestamp, tag) si riparsano dal filename con la stessa FNAME_RE.

Unica perdita: orig_rel_path (le cartelle raw non esistono più) e il flag
conflicting_label sulle copie keep (non distinguibili dagli altri borderline).
subset per le righe in qa_excluded è approssimato dai tag nel nome — cosmetico,
perché runner/evaluation/framing usano solo le righe in_poc.

Dopo la ricostruzione eseguire verify_restore.py (framing + hash dei bank).
"""
import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
DATASET = ROOT / "dataset"
OUT = ROOT / "poc_output" / "manifest.csv"

FNAME_RE = re.compile(
    r"^ADRC_AUTO_Tray(?P<tray>\w+?)_Pos(?P<pos>\w+)_Area(?P<area>\w+)_Res(?P<res>\w+?)_Scc(?P<scc>\d+)_(?P<ts>\d+)(?P<rest>.*)$",
    re.IGNORECASE,
)
REAL_DEFECTS = ["bave", "ammaccatura", "graffio", "scalino", "centrali"]
GRAY_TAGS = {"dubbio", "sporco", "accettabile"}


def canon_tag(t):
    t = t.strip().lower()
    if t.startswith("bav"): return "bave"
    if t.startswith("ammacca"): return "ammaccatura"
    if t.startswith("graffi"): return "graffio"
    if t.startswith(("dubb", "buon")): return "dubbio"
    return t


def parse_name(stem):
    m = FNAME_RE.match(stem)
    if m is None:
        raw = [canon_tag(t) for t in re.split(r"[_\s]+", stem) if t.strip()]
        return {"tray": "", "pos": "", "area": "", "res": "", "scc": "", "ts": ""}, raw, ["unparsed"]
    rec = m.groupdict()
    raw = [canon_tag(t) for t in re.split(r"[_\s]+", rec["rest"]) if t.strip()]
    return rec, raw, []


def main():
    rows = []
    for p in sorted(DATASET.rglob("*.PNG")) + sorted(DATASET.rglob("*.png")):
        rel = str(p.relative_to(ROOT))
        parts = p.relative_to(DATASET).parts
        # layout: <cond>/(train|validation)/good/<f> | <cond>/test/<defect>/<f>
        #         <cond>/borderline/<f> | qa_excluded/<flag>/<cond>/<f>
        rec, tags, flags = parse_name(p.stem)
        real = [d for d in REAL_DEFECTS if d in tags]
        gray = [t for t in tags if t in GRAY_TAGS]
        all_tags = ";".join(real + gray) or "untagged"
        cond, split, in_poc, subset, defect = parts[0], "test", True, "good", "untagged"

        if parts[0] == "qa_excluded":
            flag, cond = parts[1], parts[2]
            flags.append(flag)
            split, in_poc = "excluded", False
            subset = "scrap" if real else "good"
        elif parts[1] == "borderline":
            subset, split = "borderline", "gray"
            if real:
                defect = real[0]
                flags.append("defect_tagged_in_good")
        elif parts[1] == "test":
            subset, split, defect = "scrap", "test", parts[2]
        else:  # train/good o validation/good
            subset, split = "good", ("train" if parts[1] == "train" else "val")
            if rec["area"] != "1":
                flags.append("area_not_1")
            if not rec["pos"].isdigit():
                flags.append("pos_nonnumeric")
            if rec["res"].upper().startswith("B"):
                flags.append("resb_in_good")
        if gray:
            flags.append("gray_tag")

        rows.append({"filename": p.name, "rel_path": rel, "orig_rel_path": "", "condition": cond,
                     "subset": subset, "defect": defect, "all_tags": all_tags, "tray": rec["tray"],
                     "pos": rec["pos"], "area": rec["area"], "res_code": rec["res"],
                     "scc": rec["scc"], "timestamp": rec["ts"],
                     "qa_flags": ";".join(flags), "in_poc": in_poc, "split": split})

    man = pd.DataFrame(rows)
    if man.empty:
        sys.exit("dataset/ vuoto o non trovato — niente da ricostruire")

    # sanity check sui conteggi noti dei run di oggi (forate, in_poc)
    f = man[(man.condition == "forate") & man.in_poc]
    n_train = int(((f.subset == "good") & (f.split == "train")).sum())
    n_val = int(((f.subset == "good") & (f.split == "val")).sum())
    test_counts = f[f.subset == "scrap"].defect.value_counts().to_dict()
    known = {"bave": 91, "ammaccatura": 59, "graffio": 27}
    # val=190: nel tree dello zip 22 good sono in borderline (val+gray = 230,
    # come nel manifest originale 213+17); il confine val/gray e' cambiato e
    # le pass di riclassifica hanno ritirato altro good (val 191 -> 190 alla
    # quarta §7 pass). 432 = train dopo le sei pass di riclassifica
    # (fp/fn 2026-11-30: good 686 -> 664, val 213 -> 191; le §7 FP pass del
    # gemello image-split: 664 -> 654 -> 644 -> 634 -> 624, l'ultima con
    # 1 FP on-disk-val; train 473 -> 463 -> 453 -> 443 -> 434; un'ulteriore
    # pass 2026-12-01 bak_20261201d_reclass_fp: 2 FP on-disk-train in vasca
    # AR230907153245, good 624 -> 622, train 434 -> 432).
    ok = (n_train, n_val) == (432, 190) and all(test_counts.get(d, 0) == n for d, n in known.items())
    print(f"forate: train={n_train} (attesi 432) | val={n_val} (attesi 190) | test={test_counts}")
    if not ok:
        sys.exit("CONTEGGGI DIVERSI DAGLI ATTESI — ispezionare prima di usare il manifest")

    man.to_csv(OUT, index=False)
    print(f"manifest ricostruito -> {OUT} | {len(man)} righe")
    print(man[man.in_poc].groupby(["condition", "subset", "split"]).size())


if __name__ == "__main__":
    main()
