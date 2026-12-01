#!/usr/bin/env python3
"""One-time dataset preparation for the Area1 PatchCore POC.

Reorganizes the raw image folders into a clean, split-baked tree and emits
poc_output/manifest.csv (with provenance: original path per file). Run once,
before the notebook:

    python prepare_dataset.py --dry-run   # preview
    python prepare_dataset.py             # move files

Resulting layout (raw folders end up emptied, never deleted):

    dataset/
      forate/       train/good · validation/good · test/<defect|untagged> · borderline/
      non_forate/   same
      qa_excluded/  area_not_1/<condition>/ · conflicting_label/<condition>/

Split logic identical to the study: good images stratified 80/20 by tray batch
(seed 42), one tray never straddles train/validation; scraps -> test/<defect>;
gray-zone tags (dubbio/dubbia/buono/buona/sporco/accettabile) and the
"scarti leggeri considerati buoni" folder -> borderline.
"""
import os
import random
import re
import shutil
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "poc_output"
DATASET = ROOT / "dataset"
DRY_RUN = "--dry-run" in sys.argv

FOLDER_MAP = {
    ("forate", "good"): ROOT / "Immagini buone/Area1-Forate",
    ("non_forate", "good"): ROOT / "Immagini buone/Area 1-Non forate",
    ("forate", "scrap"): ROOT / "Immagini scarto/Area1-Forate",
    ("non_forate", "scrap"): ROOT / "Immagini scarto/Area1_NON forate",
}
FNAME_RE = re.compile(
    r"^ADRC_AUTO_Tray(?P<tray>\w+?)_Pos(?P<pos>\w+)_Area(?P<area>\w+)_Res(?P<res>\w+?)_Scc(?P<scc>\d+)_(?P<ts>\d+)(?P<rest>.*)$",
    re.IGNORECASE,
)
REAL_DEFECTS = ["bave", "ammaccatura", "graffio", "scalino", "centrali"]
GRAY_TAGS = {"dubbio", "sporco", "accettabile"}
EMPTY_REC = {"tray": "", "pos": "", "area": "", "res": "", "scc": "", "ts": ""}


def canon_tag(tag):
    t = tag.strip().lower()
    if t.startswith("bav"):
        return "bave"
    if t.startswith("ammacca"):
        return "ammaccatura"
    if t.startswith("graffi"):
        return "graffio"
    if t.startswith(("dubb", "buon")):
        return "dubbio"
    return t


def assign_split(g, val_frac=0.2, seed=42):
    trays = g.tray.unique().tolist()
    rnd = random.Random(seed)
    rnd.shuffle(trays)
    target = int(len(g) * val_frac)
    val_trays, acc = set(), 0
    for t in trays:
        if acc < target:
            val_trays.add(t)
            acc += int((g.tray == t).sum())
    return ["val" if t in val_trays else "train" for t in g.tray]


def parse_rows():
    rows = []
    for (condition, folder_subset), folder in FOLDER_MAP.items():
        for dirpath, _, files in os.walk(folder):
            for fname in sorted(files):
                if not fname.lower().endswith(".png"):
                    continue
                p = Path(dirpath) / fname
                m = FNAME_RE.match(p.stem)
                flags, defect, all_tags, rec = [], "untagged", "untagged", EMPTY_REC
                if m is None:
                    flags.append("unparsed")
                    subset = folder_subset
                    raw = [canon_tag(t) for t in re.split(r"[_\s]+", p.stem) if t.strip()]
                    real = [d for d in REAL_DEFECTS if d in raw]
                    if real and folder_subset == "scrap":
                        subset, defect = "scrap", real[0]
                        all_tags = ";".join(real)
                else:
                    rec = m.groupdict()
                    raw = [t for t in re.split(r"[_\s]+", m.group("rest")) if t.strip()]
                    tags = [canon_tag(t) for t in raw]
                    real = [d for d in REAL_DEFECTS if d in tags]
                    gray = [t for t in tags if t in GRAY_TAGS]
                    all_tags = ";".join(real + gray) or "untagged"
                    in_borderline_dir = "scarti leggeri" in str(p)
                    if folder_subset == "good":
                        if real:
                            subset, defect = "borderline", real[0]
                            flags.append("defect_tagged_in_good")
                        elif gray or in_borderline_dir:
                            subset = "borderline"
                        else:
                            subset = "good"
                    else:
                        if real:
                            subset, defect = "scrap", real[0]
                        elif gray or in_borderline_dir:
                            subset = "borderline"
                        else:
                            subset = "scrap"
                    if gray:
                        flags.append("gray_tag")
                    if rec["area"] != "1":
                        flags.append("area_not_1")
                    if not rec["pos"].isdigit():
                        flags.append("pos_nonnumeric")
                    if folder_subset == "good" and rec["res"].upper().startswith("B"):
                        flags.append("resb_in_good")
                rows.append({"filename": fname, "orig_rel_path": str(p.relative_to(ROOT)), "condition": condition,
                             "subset": subset, "defect": defect, "all_tags": all_tags,
                             "tray": rec["tray"], "pos": rec["pos"], "area": rec["area"], "res_code": rec["res"],
                             "scc": rec["scc"], "timestamp": rec["ts"],
                             "qa_flags": ";".join(flags),
                             "in_poc": ("area_not_1" not in flags),
                             })
    return pd.DataFrame(rows)


def dest_for(r):
    if not r.in_poc:
        flags = [f for f in str(r.qa_flags).split(";") if f in ("area_not_1", "conflicting_label", "unparsed")]
        return DATASET / "qa_excluded" / (flags[0] if flags else "other") / r.condition / r.filename
    if r.subset == "borderline":
        return DATASET / r.condition / "borderline" / r.filename
    if r.subset == "good":
        return DATASET / r.condition / ("train/good" if r.split == "train" else "validation/good") / r.filename
    return DATASET / r.condition / "test" / r.defect / r.filename


def main():
    OUT.mkdir(exist_ok=True)
    manifest = parse_rows()
    if manifest.empty:
        sys.exit("No PNG files found under the raw folders — dataset already prepared?")
    n_raw = len(manifest)

    dropped = []
    dup_mask = manifest.duplicated(subset=["condition", "filename"], keep=False)
    if dup_mask.any():
        for _, g in manifest[dup_mask].groupby(["condition", "filename"]):
            g = g.assign(_tagged=g.all_tags != "untagged")
            keep = g.sort_values(["_tagged", "orig_rel_path"], ascending=[False, True]).index[0]
            dropped += [i for i in g.index if i != keep]
            manifest.loc[keep, "qa_flags"] += ";conflicting_label"
            manifest.loc[keep, "subset"] = "borderline"
        print(f"conflicting labels (same file in good and scrap): {len(dropped)} duplicates -> qa_excluded/conflicting_label, kept copies -> borderline")

    manifest["split"] = "test"
    for cond in manifest.condition.unique():
        good = manifest[(manifest.condition == cond) & (manifest.subset == "good") & manifest.in_poc]
        manifest.loc[good.index, "split"] = assign_split(good)
    manifest.loc[manifest.subset == "borderline", "split"] = "gray"
    manifest.loc[~manifest.in_poc, "split"] = "excluded"

    plans = []
    for i, r in manifest.drop(index=dropped).iterrows():
        plans.append((i, dest_for(r)))
    for i in dropped:
        r = manifest.loc[i]
        plans.append((i, DATASET / "qa_excluded" / "conflicting_label" / r.condition / r.filename))

    layout = Counter(str(dst.relative_to(DATASET)).rsplit("/", 1)[0] for _, dst in plans)
    print(f"\nraw images: {n_raw} | planned files: {len(plans)}")
    for k in sorted(layout):
        print(f"  dataset/{k}: {layout[k]}")

    if DRY_RUN:
        print("\ndry run — nothing moved, manifest not written")
        return

    for i, dst in plans:
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(ROOT / manifest.loc[i, "orig_rel_path"]), str(dst))

    manifest["rel_path"] = [str(dst.relative_to(ROOT)) for _, dst in plans]
    manifest = manifest.drop(index=dropped).reset_index(drop=True)
    manifest = manifest[["filename", "rel_path", "orig_rel_path", "condition", "subset", "defect",
                         "all_tags", "tray", "pos", "area", "res_code", "scc", "timestamp",
                         "qa_flags", "in_poc", "split"]]
    manifest.to_csv(OUT / "manifest.csv", index=False)

    leftover = 0
    for folder_root in {p.parent for p in FOLDER_MAP.values()}:
        for dirpath, _, files in os.walk(folder_root):
            leftover += sum(1 for f in files if f.lower().endswith(".png"))
    print(f"\nmoved: {len(plans)} files | leftover PNGs in raw folders: {leftover}")
    print(f"manifest -> {OUT / 'manifest.csv'}")


if __name__ == "__main__":
    main()
