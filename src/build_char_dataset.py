"""Phase 3 — Construction du dataset de caractères étiquetés.

Étapes :
    1. Plaques utilisables :
         - source « annotations » (défaut) : fusion des fichiers de Sara et Marwa
           (src.merge_annotations), puis plaques au statut « valide » avec
           segmentation_ok = 1 (autant de lettres que de caractères découpés, aucune case
           décochée). Les copies (colonne copie_de) sont ignorées : ce sont les mêmes pixels.
         - source « provisional » : annotations PROVISOIRES (src.provisional_annotations,
           annotations/plates_provisional.csv), mêmes filtres. Tous les résultats qui en
           découlent sont marqués « PROVISOIRE ».
         - source « reference » : les 43 plaques de annotations/plates_reference_sample.csv,
           gardées si leur nombre de lettres est égal au nombre de caractères découpés.
           Sert seulement à tester que le code s'exécute.
    2. Chaque plaque est re-segmentée (src.segment_chars) ; si le nombre de caractères a
       changé depuis l'annotation, la plaque est écartée (et signalée).
    3. Le i-ème caractère reçoit la i-ème lettre du texte, puis il est normalisé en 20x20
       en gardant ses proportions (src.features.normalize_char).
    4. Découpage train / test PAR GROUPE de photos (annotations/image_groups.csv) : on
       reprend le découpage du détecteur (train -> train, val -> test). Tous les caractères
       d'une photo et de ses copies sont du même côté, et les photos de test n'ont été vues
       ni par YOLO ni par le classifieur (utile pour l'évaluation de bout en bout, étape 4).

Sorties :
    data/chars/dataset_<source>.npz      X (n, 20, 20) uint8, y, groups, split, crops, index
    outputs/char_dataset_<source>.json   répartition des classes, plaques écartées
    outputs/char_dataset_<source>_classes.png   nombre de caractères par classe (train / test)
    outputs/char_dataset_<source>_samples.png   exemples par classe

Usage :
    python -m src.build_char_dataset                     # vraies annotations
    python -m src.build_char_dataset --source provisional  # annotations provisoires (non relues)
    python -m src.build_char_dataset --source reference  # test sur les 43 plaques de référence
"""

from __future__ import annotations

import argparse
import csv
import json
import string
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from src.annotate import PLATES_DIR, crop_image, normalize_text
from src.duplicates import GROUPS_CSV, load_groups
from src.features import CHAR_SIZE, normalize_char
from src.paths import CHARS_DIR, OUTPUTS_DIR
from src.segment_chars import REFERENCE_CSV, SEGMENTATION_VERSION, options_for, segment_plate

CLASSES = list(string.digits + string.ascii_uppercase)  # les 36 classes : 0-9 puis A-Z
RARE_THRESHOLD = 10  # en dessous de 10 exemples d'entraînement, une classe est « rare »
SPLIT_NAMES = {"train": "train", "val": "test"}
SOURCES = ("annotations", "provisional", "reference")
# Mention ajoutée à toutes les sorties (figures, tableaux) quand les étiquettes ne sont pas relues.
SOURCE_TAGS = {"annotations": "",
               "provisional": "PROVISOIRE — annotations non relues",
               "reference": "TEST DU CODE — 43 plaques de référence, scores non significatifs"}


def source_tag(source: str) -> str:
    return SOURCE_TAGS.get(source, "")


def plate_truth_csv(source: str) -> Path:
    """Fichier « une ligne par plaque » (texte, statut, copies) de la source, (re)généré si besoin."""
    if source == "annotations":
        from src.annotate import ANNOTATEURS, csv_path
        from src.merge_annotations import MERGED_CSV, merge
        if not any(csv_path(a).exists() for a in ANNOTATEURS):
            raise SystemExit("Aucun fichier annotations/plates_<annotateur>.csv : annotez d'abord les plaques "
                             "(python -m src.annotate --annotateur sara|marwa), ou utilisez --source provisional.")
        merge()
        return MERGED_CSV
    if source == "provisional":
        from src.provisional_annotations import PROVISIONAL_CSV, build as build_provisional
        build_provisional()
        return PROVISIONAL_CSV
    raise ValueError(f"pas de fichier de plaques pour la source {source!r}")


def usable_plates(source: str) -> list[dict]:
    """Liste de {crop, texte, n_segmentes} des plaques dont on peut étiqueter les caractères."""
    if source in ("annotations", "provisional"):
        with open(plate_truth_csv(source), newline="", encoding="utf-8") as f:
            return [{"crop": r["crop"], "texte": r["texte"], "n_segmentes": int(r["n_segmentes"]),
                     "segmentation": r.get("segmentation") or "1"}
                    for r in csv.DictReader(f)
                    if r["statut"] == "valide" and r["segmentation_ok"] == "1" and not r["copie_de"]]
    if source == "reference":
        out = []
        with open(REFERENCE_CSV, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                out.append({"crop": r["crop"], "texte": normalize_text(r["text"]), "n_segmentes": None,
                            "segmentation": SEGMENTATION_VERSION})
        return out
    raise ValueError(source)


def build(source: str = "annotations", size: int = CHAR_SIZE) -> dict:
    groups = load_groups(GROUPS_CSV)
    plates = usable_plates(source)
    X, y, grp, split, crops, index = [], [], [], [], [], []
    skipped = []
    for p in plates:
        img = cv2.imread(str(PLATES_DIR / p["crop"]))
        if img is None:
            skipped.append({"crop": p["crop"], "raison": "image introuvable"})
            continue
        # Même segmentation que celle montrée à l'annotation : sinon les lettres pourraient se décaler.
        seg = segment_plate(img, opts=options_for(p["segmentation"]))
        n, texte = len(seg.boxes), p["texte"]
        expected = p["n_segmentes"] if p["n_segmentes"] is not None else len(texte)
        if n != expected or n != len(texte):
            skipped.append({"crop": p["crop"], "raison": f"{n} caractères découpés pour « {texte} » ({len(texte)})"})
            continue
        g = groups[crop_image(p["crop"])]
        for i, (mask, letter) in enumerate(zip(seg.chars, texte)):
            X.append(normalize_char(mask, size))
            y.append(letter)
            grp.append(g["group"])
            split.append(SPLIT_NAMES[g["split"]])
            crops.append(p["crop"])
            index.append(i)

    X = np.stack(X) if X else np.zeros((0, size, size), np.uint8)
    y, grp, split = np.array(y), np.array(grp), np.array(split)
    CHARS_DIR.mkdir(parents=True, exist_ok=True)
    out_npz = CHARS_DIR / f"dataset_{source}.npz"
    np.savez_compressed(out_npz, X=X, y=y, groups=grp, split=split, crops=np.array(crops), index=np.array(index))

    counts = {c: {"train": int(((y == c) & (split == "train")).sum()), "test": int(((y == c) & (split == "test")).sum())}
              for c in CLASSES}
    rare = [c for c in CLASSES if counts[c]["train"] < RARE_THRESHOLD]
    summary = {
        "source": source, "avertissement": source_tag(source), "size": size, "plaques_utilisables": len(plates),
        "plaques_gardees": len(set(crops)), "plaques_ecartees": skipped,
        "caracteres": int(len(y)), "train": int((split == "train").sum()), "test": int((split == "test").sum()),
        "photos_train": int(len(set(grp[split == "train"]))), "photos_test": int(len(set(grp[split == "test"]))),
        "groupes_a_cheval": sorted(set(grp[split == "train"]) & set(grp[split == "test"])),
        "classes": counts, "classes_absentes": [c for c in CLASSES if counts[c]["train"] + counts[c]["test"] == 0],
        "classes_rares": rare, "seuil_rare": RARE_THRESHOLD,
    }
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    (OUTPUTS_DIR / f"char_dataset_{source}.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    plot_classes(counts, OUTPUTS_DIR / f"char_dataset_{source}_classes.png", source)
    plot_samples(X, y, OUTPUTS_DIR / f"char_dataset_{source}_samples.png")
    report(summary, out_npz)
    return summary


def report(s: dict, out_npz: Path) -> None:
    print(f"[ok] {out_npz}" + (f"   *** {s['avertissement']} ***" if s["avertissement"] else ""))
    print(f"  plaques : {s['plaques_gardees']} gardées sur {s['plaques_utilisables']} utilisables "
          f"({len(s['plaques_ecartees'])} écartées)")
    print(f"  caractères : {s['caracteres']} (train {s['train']} / test {s['test']}) ; "
          f"photos : train {s['photos_train']} / test {s['photos_test']} ; groupes à cheval : {len(s['groupes_a_cheval'])}")
    print("  classe : train / test")
    line = []
    for c in CLASSES:
        line.append(f"{c}:{s['classes'][c]['train']}/{s['classes'][c]['test']}")
        if len(line) == 12:
            print("   ", "  ".join(line)); line = []
    if line:
        print("   ", "  ".join(line))
    print(f"  classes absentes : {s['classes_absentes'] or 'aucune'}")
    print(f"  classes rares (< {s['seuil_rare']} en train) : {s['classes_rares'] or 'aucune'}")


def plot_classes(counts: dict, out: Path, source: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    tr = np.array([counts[c]["train"] for c in CLASSES])
    te = np.array([counts[c]["test"] for c in CLASSES])
    fig, ax = plt.subplots(figsize=(12, 4))
    x = np.arange(len(CLASSES))
    ax.bar(x, tr, width=0.72, color="#257de0", label="train", edgecolor="white", linewidth=1)
    ax.bar(x, te, width=0.72, bottom=tr, color="#f47230", label="test", edgecolor="white", linewidth=1)
    ax.axhline(RARE_THRESHOLD, color="#666666", lw=1, ls="--")
    ax.text(len(CLASSES) - 0.5, RARE_THRESHOLD, f" seuil « rare » : {RARE_THRESHOLD} en train",
            va="bottom", ha="right", fontsize=9, color="#666666")
    ax.set_xticks(x, CLASSES)
    ax.set_ylabel("nombre de caractères")
    tag = source_tag(source)
    ax.set_title(f"Répartition des 36 classes (source : {source})" + (f"\n{tag}" if tag else ""), loc="left",
                 color="#191919")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(axis="y", color="#e5e5e5", lw=0.8)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    plt.close(fig)


def plot_samples(X: np.ndarray, y: np.ndarray, out: Path, per_class: int = 12) -> None:
    """Une ligne par classe présente : jusqu'à `per_class` exemples normalisés."""
    present = [c for c in CLASSES if (y == c).any()]
    if not present:
        return
    s, pad = X.shape[1], 2
    cell = s * 2 + pad
    sheet = np.full((len(present) * cell, (per_class + 1) * cell), 255, np.uint8)
    for r, c in enumerate(present):
        cv2.putText(sheet, c, (8, r * cell + cell - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.9, 0, 2)
        for k, i in enumerate(np.flatnonzero(y == c)[:per_class]):
            big = cv2.resize(X[i], (s * 2, s * 2), interpolation=cv2.INTER_NEAREST)
            sheet[r * cell: r * cell + s * 2, (k + 1) * cell: (k + 1) * cell + s * 2] = big
    cv2.imwrite(str(out), sheet)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source", choices=list(SOURCES), default="annotations")
    p.add_argument("--size", type=int, default=CHAR_SIZE, help="Côté du carré (20 par défaut, 28 pour comparer).")
    a = p.parse_args(argv)
    build(a.source, a.size)
    return 0


if __name__ == "__main__":
    sys.exit(main())
