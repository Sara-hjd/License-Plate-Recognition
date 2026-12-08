"""Annotations PROVISOIRES, pour avancer avant la relecture humaine.

Sources, par ordre de priorité :
    1. annotations déjà validées dans annotations/plates_sara.csv et plates_marwa.csv
       (lus seulement, JAMAIS modifiés) : statut définitif -> repris tel quel ;
    2. propositions de lecture (annotations/plates_proposals.csv) ;
    3. plaques de référence (annotations/plates_reference_sample.csv).

Règles de sélection (voir docs/journal_decisions.md) :
    - propositions : texte lu SANS hésitation (colonne doute vide, et aucune remarque du type
      « à vérifier », « à comparer », « peut-être », « coupé », « ou C5 ») ;
    - mots fantaisie : seulement ceux jugés parfaitement lisibles (liste FANTAISIE_LISIBLES) ;
    - exclus : hésitations, illisibles, hors latin, « pas une plaque » ;
    - plaques de référence : seulement les formats officiels d'un pays connu
      (IN, GB, CA, NL, SG, DK), car elles n'ont pas de colonne « doute » ; IM4U555 exclue (I/1).

Sortie : annotations/plates_provisional.csv (mêmes colonnes que la fusion
plates_annotations.csv + `raison`), copies propagées comme dans src.merge_annotations.
Ces annotations ne sont PAS relues : tous les résultats qui en dépendent sont provisoires.

Usage :
    python -m src.provisional_annotations
"""

from __future__ import annotations

import csv
import sys
from collections import Counter
from pathlib import Path

import cv2

from src.annotate import (ANNOT_DIR, ANNOTATEURS, DONE, FIELDS, PLATES_DIR, PROPOSALS_CSV, _num, crop_image,
                          csv_path, load_annotations, normalize_text)
from src.duplicates import GROUPS_CSV, load_groups
from src.segment_chars import REFERENCE_CSV, SEGMENTATION_VERSION, segment_plate

PROVISIONAL_CSV = ANNOT_DIR / "plates_provisional.csv"
COLUMNS = FIELDS + ["copie_de", "raison"]

# Mots personnalisés jugés parfaitement lisibles (grands, nets, sans symbole au milieu du mot).
FANTAISIE_LISIBLES = {
    "Cars6_0.png", "Cars22_0.png", "Cars32_0.png", "Cars37_0.png", "Cars62_0.png", "Cars94_0.png",
    "Cars113_0.png", "Cars164_0.png", "Cars208_0.png", "Cars213_0.png", "Cars306_0.png", "Cars343_0.png",
    "Cars356_0.png", "Cars396_0.png",
}
# Remarques qui trahissent une hésitation même sans colonne « doute ».
HESITATION_MARKERS = ("à vérifier", "à comparer", "peut-être", "coupé", "hors du cadre", " ou C5", "FDX")
REFERENCE_COUNTRIES = {"IN", "GB", "CA", "NL", "SG", "DK"}
REFERENCE_EXCLUDED = {"Cars328_0.png": "IM4U555 : hésitation I/1"}


def _n_seg(crop: str) -> int:
    return len(segment_plate(cv2.imread(str(PLATES_DIR / crop))).boxes)


def _row(crop: str, groups: dict, statut: str, texte: str, source: str, raison: str, annotateur: str = "") -> dict:
    n = _n_seg(crop) if statut == "valide" else ""
    img = crop_image(crop)
    return {"crop": crop, "image": img, "groupe": groups[img]["group"], "annotateur": annotateur,
            "statut": statut, "texte": texte, "n_segmentes": n,
            "segmentation_ok": int(statut == "valide" and texte != "" and len(texte) == n),
            "caracteres_refuses": "", "modifie_le": "", "source": source, "proposition": "", "doute": "",
            "note": "", "segmentation": SEGMENTATION_VERSION, "copie_de": "", "raison": raison}


def _category(raison: str) -> str:
    for key in ("hésitation", "proposé illisible", "proposé hors_latin", "proposé pas_une_plaque", "fantaisie",
                "statut humain"):
        if raison.startswith(key):
            return key
    return "référence exclue"


def build(out: Path = PROVISIONAL_CSV) -> dict:
    groups = load_groups(GROUPS_CSV)
    rows: dict[str, dict] = {}

    # 1. Annotations humaines définitives (lecture seule).
    for a in ANNOTATEURS:
        for crop, r in load_annotations(csv_path(a)).items():
            if r["statut"] in DONE:
                keep = r["statut"] == "valide"
                row = _row(crop, groups, "valide" if keep else "exclue", r["texte"] if keep else "",
                           "validee", "" if keep else f"statut humain : {r['statut']}", a)
                if keep:  # on garde le jugement humain sur la segmentation (cases décochées)
                    row["segmentation_ok"] = int(r["segmentation_ok"] == "1")
                    row["caracteres_refuses"] = r["caracteres_refuses"]
                    # ... et la segmentation qui était affichée (version 1 si la colonne est vide)
                    row["n_segmentes"] = r["n_segmentes"]
                    row["segmentation"] = r.get("segmentation") or "1"
                rows[crop] = row

    # 2. Propositions de lecture.
    with open(PROPOSALS_CSV, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            crop = r["crop"]
            if crop in rows:
                continue
            prop, note = r["proposition"], r["note"]
            if prop and prop != "fantaisie":
                rows[crop] = _row(crop, groups, "exclue", "", "proposition", f"proposé {prop}", r["annotateur"])
            elif r["doute"]:
                rows[crop] = _row(crop, groups, "exclue", "", "proposition", f"hésitation {r['doute']}", r["annotateur"])
            elif any(m in note for m in HESITATION_MARKERS):
                rows[crop] = _row(crop, groups, "exclue", "", "proposition", f"hésitation : {note}", r["annotateur"])
            elif prop == "fantaisie" and crop not in FANTAISIE_LISIBLES:
                rows[crop] = _row(crop, groups, "exclue", "", "proposition", "fantaisie pas parfaitement lisible",
                                  r["annotateur"])
            else:
                rows[crop] = _row(crop, groups, "valide", normalize_text(r["texte"]), "proposition",
                                  "fantaisie lisible" if prop else "", r["annotateur"])

    # 3. Plaques de référence (ramenées sur la copie représentante du groupe).
    with open(REFERENCE_CSV, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            img, k = crop_image(r["crop"]), Path(r["crop"]).stem.rpartition("_")[2]
            crop = f"{groups[img]['group']}_{k}.png"
            if crop in rows or not (PLATES_DIR / crop).exists():
                continue
            if r["crop"] in REFERENCE_EXCLUDED:
                rows[crop] = _row(crop, groups, "exclue", "", "reference", REFERENCE_EXCLUDED[r["crop"]])
            elif r["country"] not in REFERENCE_COUNTRIES:
                rows[crop] = _row(crop, groups, "exclue", "", "reference",
                                  f"référence hors format officiel connu ({r['country']})")
            else:
                rows[crop] = _row(crop, groups, "valide", normalize_text(r["text"]), "reference", "")

    # 4. Copies identiques : même texte (comme src.merge_annotations).
    members: dict[str, list[str]] = {}
    for img, g in groups.items():
        members.setdefault(g["group"], []).append(img)
    copies = {}
    for crop, row in rows.items():
        k = Path(crop).stem.rpartition("_")[2]
        for img in members.get(row["groupe"], []):
            twin = f"{img}_{k}.png"
            if img != row["image"] and twin not in rows and (PLATES_DIR / twin).exists():
                copies[twin] = {**row, "crop": twin, "image": img, "copie_de": crop}
    rows.update(copies)

    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        for crop in sorted(rows, key=_num):
            w.writerow({c: rows[crop].get(c, "") for c in COLUMNS})

    orig = [r for r in rows.values() if not r["copie_de"]]
    kept = [r for r in orig if r["statut"] == "valide"]
    summary = {
        "plaques": len(orig), "copies": len(copies),
        "gardees": len(kept), "gardees_par_source": dict(Counter(r["source"] for r in kept)),
        "segmentation_ok": sum(r["segmentation_ok"] for r in kept),
        "caracteres_etiquetables": sum(int(r["n_segmentes"]) for r in kept if r["segmentation_ok"]),
        "exclues": dict(Counter(_category(r["raison"]) for r in orig if r["statut"] != "valide")),
    }
    print(f"[ok] {out}  (annotations PROVISOIRES, non relues)")
    for k, v in summary.items():
        print(f"  {k} : {v}")
    return summary


if __name__ == "__main__":
    build()
    sys.exit(0)
