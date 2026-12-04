"""Détection des images en double dans le dataset (pour éviter les fuites de données).

Deux images sont considérées comme des copies si :
    1. leurs pixels sont identiques (hash md5 du contenu décodé), ou
    2. elles ont la même taille et une empreinte perceptuelle (dHash 16x16) quasi identique :
       ce sont alors les mêmes photos ré-enregistrées avec d'infimes différences de pixels
       (ex. Cars219 / Cars243 / Cars424).

Chaque groupe de copies est identifié par son « représentant » : l'image de plus petit numéro.
Le résultat est sauvegardé dans annotations/image_groups.csv (image, groupe, split), qui sert :
    - au découpage train/val par groupe (src.convert_voc_to_yolo) ;
    - à l'annotation (on n'annote qu'une copie par groupe) ;
    - à l'étape 3 (les caractères d'un même groupe restent ensemble en train ou en test).

Usage :
    python -m src.duplicates          # affiche un résumé des groupes
"""

from __future__ import annotations

import csv
import hashlib
from pathlib import Path

import cv2
import numpy as np

from src.paths import RAW_IMAGES_DIR, ROOT
from src.preprocessing import load_image

GROUPS_CSV = ROOT / "annotations" / "image_groups.csv"
DHASH_SIZE = 16
DHASH_MAX_DIST = 10  # bits différents sur 256 : ~4 %


def _num(stem: str) -> int:
    digits = "".join(ch for ch in stem if ch.isdigit())
    return int(digits) if digits else 0


def pixel_hash(img: np.ndarray) -> str:
    """Empreinte exacte du contenu : deux images aux pixels identiques ont le même hash."""
    return hashlib.md5(img.tobytes() + str(img.shape).encode()).hexdigest()


def dhash(img: np.ndarray, size: int = DHASH_SIZE) -> np.ndarray:
    """Empreinte perceptuelle : l'image réduite à size x (size+1) en gris, puis 1 bit par
    comparaison de deux pixels voisins (« plus clair que le voisin de droite ? »)."""
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    g = cv2.resize(g, (size + 1, size), interpolation=cv2.INTER_AREA)
    return (g[:, 1:] > g[:, :-1]).ravel()


def find_duplicate_groups(image_paths: list[Path]) -> dict[str, str]:
    """Retourne {nom d'image (sans extension) -> représentant de son groupe de copies}."""
    paths = sorted(image_paths, key=lambda p: _num(p.stem))
    stems = [p.stem for p in paths]
    parent = {s: s for s in stems}

    def find(s: str) -> str:
        while parent[s] != s:
            parent[s] = parent[parent[s]]
            s = parent[s]
        return s

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:  # le représentant est l'image de plus petit numéro
            lo, hi = sorted((ra, rb), key=_num)
            parent[hi] = lo

    exact: dict[str, str] = {}
    sigs = []
    for p in paths:
        img = load_image(p)
        h = pixel_hash(img)
        if h in exact:
            union(exact[h], p.stem)
        else:
            exact[h] = p.stem
        sigs.append((p.stem, img.shape[:2], dhash(img)))

    for i, (a, shape_a, ha) in enumerate(sigs):
        for b, shape_b, hb in sigs[i + 1 :]:
            if shape_a == shape_b and int((ha != hb).sum()) <= DHASH_MAX_DIST:
                union(a, b)
    return {s: find(s) for s in stems}


def save_groups(groups: dict[str, str], splits: dict[str, str] | None = None, path: Path = GROUPS_CSV) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["image", "group", "split"])
        for s in sorted(groups, key=_num):
            w.writerow([s, groups[s], (splits or {}).get(s, "")])
    return path


def load_groups(path: Path = GROUPS_CSV) -> dict[str, dict]:
    """{image -> {"group": représentant, "split": train/val}} depuis annotations/image_groups.csv."""
    with open(path, newline="") as f:
        return {r["image"]: {"group": r["group"], "split": r["split"]} for r in csv.DictReader(f)}


def summarize(groups: dict[str, str]) -> dict:
    sizes: dict[str, int] = {}
    for g in groups.values():
        sizes[g] = sizes.get(g, 0) + 1
    multi = {g: n for g, n in sizes.items() if n > 1}
    return {
        "images": len(groups),
        "unique_images": len(sizes),
        "groups_with_copies": len(multi),
        "extra_copies": sum(n - 1 for n in multi.values()),
        "largest_group": max(sizes.values()),
    }


if __name__ == "__main__":
    g = find_duplicate_groups(sorted(RAW_IMAGES_DIR.glob("*.png")))
    print(summarize(g))
