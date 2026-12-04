"""Fusion des annotations de Sara et Marwa en un seul fichier.

Entrées  : annotations/plates_sara.csv, annotations/plates_marwa.csv (outil src.annotate)
Sortie   : annotations/plates_annotations.csv
    - une ligne par plaque annotée ;
    - le texte de chaque plaque est recopié sur les copies identiques de son image
      (annotations/image_groups.csv), colonne `copie_de` = plaque d'origine ;
    - si une même plaque apparaît dans les deux fichiers, la version la plus récente gagne
      (et le conflit est signalé).

Usage :
    python -m src.merge_annotations
"""

from __future__ import annotations

import csv
import sys
from collections import Counter
from pathlib import Path

from src.annotate import ANNOT_DIR, ANNOTATEURS, FIELDS, PLATES_DIR, _num, crop_image, csv_path, load_annotations
from src.duplicates import GROUPS_CSV, load_groups

MERGED_CSV = ANNOT_DIR / "plates_annotations.csv"


def merge(paths: list[Path] | None = None, out: Path = MERGED_CSV, plates_dir: Path = PLATES_DIR) -> dict:
    paths = paths or [csv_path(a) for a in ANNOTATEURS]
    merged: dict[str, dict] = {}
    conflicts = []
    for p in paths:
        for crop, row in load_annotations(p).items():
            if crop in merged:
                conflicts.append(crop)
                if row["modifie_le"] <= merged[crop]["modifie_le"]:
                    continue
            merged[crop] = {**row, "copie_de": ""}

    # Propagation aux copies identiques (même groupe, même numéro de plaque _k).
    groups = load_groups(GROUPS_CSV)
    members: dict[str, list[str]] = {}
    for img, g in groups.items():
        members.setdefault(g["group"], []).append(img)
    copies = {}
    for crop, row in merged.items():
        k = Path(crop).stem.rpartition("_")[2]
        for img in members.get(groups[crop_image(crop)]["group"], []):
            twin = f"{img}_{k}.png"
            if img != crop_image(crop) and twin not in merged and (plates_dir / twin).exists():
                copies[twin] = {**row, "crop": twin, "image": img, "copie_de": crop}
    merged.update(copies)

    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS + ["copie_de"])
        w.writeheader()
        for crop in sorted(merged, key=_num):
            w.writerow({k: merged[crop].get(k, "") for k in FIELDS + ["copie_de"]})

    originals = [r for r in merged.values() if not r["copie_de"]]
    usable = [r for r in originals if r["statut"] == "valide" and r["segmentation_ok"] == "1"]
    n_chars = sum(int(r["n_segmentes"]) - len([x for x in r["caracteres_refuses"].split(";") if x]) for r in usable)
    summary = {
        "plaques_annotees": len(originals),
        "copies_propagees": len(copies),
        "statuts": dict(Counter(r["statut"] for r in originals)),
        "plaques_utilisables_pour_les_caracteres": len(usable),
        "caracteres_etiquetes": n_chars,
        "conflits": conflicts,
    }
    print(f"[ok] {out}")
    for k, v in summary.items():
        print(f"  {k} : {v}")
    if summary["statuts"].get("a_verifier"):
        print("  [attention] des plaques sont encore « à vérifier » : elles ne seront pas utilisées telles quelles.")
    return summary


if __name__ == "__main__":
    merge()
    sys.exit(0)
