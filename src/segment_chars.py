"""Phase 2b — Segmentation des caractères d'une plaque recadrée, par contours OpenCV.

Étapes (une plaque recadrée -> une liste d'images de caractères, dans l'ordre de lecture) :
    1. agrandissement à une hauteur fixe (PLATE_HEIGHT = 200 px), proportions conservées ;
    2. niveaux de gris ;
    3. binarisation (seuillage adaptatif retenu ; Otsu disponible), dans les DEUX polarités :
         - « caractères sombres sur fond clair » (cas le plus courant),
         - « caractères clairs sur fond sombre » (plaques noires, rouges, vertes...) ;
       dans les deux cas l'image binaire a les caractères en BLANC (255) ;
    4. ouverture puis fermeture 3x3 (src.preprocessing.open_close) ;
    5. cv2.findContours (RETR_CCOMP : contours extérieurs de chaque tache blanche, même
       si elle est entourée par le cadre de la plaque) ;
    6. filtrage géométrique : hauteur par rapport à la plaque, ratio largeur/hauteur, aire,
       contact avec le bord, puis cohérence des hauteurs entre caractères ;
    7. (version 2) séparation des caractères collés : une tache de la bonne hauteur mais au moins
       1,6 fois trop large est coupée dans les « creux » de sa projection verticale ;
    8. (version 2) les premiers / derniers « caractères » qui sont en fait une bande bleue, un
       drapeau ou un bord de cadre (couleur, isolement, alignement, épaisseur) sont retirés ;
    9. la polarité retenue est celle qui donne le plus de caractères plausibles ;
   10. tri dans l'ordre de lecture : par ligne (plaques sur 2 lignes), puis de gauche à droite.

Versions : SEGMENTATION_VERSION est enregistrée avec chaque annotation ; une plaque annotée en
version 1 est toujours redécoupée en version 1 (options_for), pour que ses lettres ne se décalent pas.

Usage :
    python -m src.segment_chars --plate data/plates/all/Cars0_0.png     # figure étape par étape
    python -m src.segment_chars --compare                               # compare les binarisations
    python -m src.segment_chars --ablation                              # mesure les améliorations (v2)
    python -m src.segment_chars                                         # segmente data/plates/all/
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from tqdm import tqdm  # noqa: E402

from src.paths import CHARS_DIR, DATA_DIR, OUTPUTS_DIR, ROOT  # noqa: E402
from src.preprocessing import PLATE_MORPH_KERNEL, open_close, opening  # noqa: E402

PLATES_DIR = DATA_DIR / "plates" / "all"
SEGMENTED_DIR = CHARS_DIR / "segmented"
REFERENCE_CSV = ROOT / "annotations" / "plates_reference_sample.csv"
PLATE_HEIGHT = 200  # hauteur fixe après agrandissement (mesures : docs/explications.md, étape 2c)


# --------------------------------------------------------------------------- #
# Paramètres
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class BinarizeParams:
    method: str = "adaptive"  # "otsu" ou "adaptive" (adaptatif retenu après comparaison)
    blur: int = 0  # flou gaussien avant Otsu (0 = aucun)
    block_size: int = 51  # adaptatif : taille du voisinage (impair), ~ 1/4 de la hauteur de la plaque
    C: int = 10  # adaptatif : marge en niveaux de gris par rapport à la moyenne locale
    morph_kernel: int = PLATE_MORPH_KERNEL  # ouverture/fermeture sur l'image binaire (1 = aucune)


@dataclass(frozen=True)
class CharFilterParams:
    """Seuils de filtrage des contours, exprimés par rapport à la plaque agrandie (H = PLATE_HEIGHT)."""

    min_height_ratio: float = 0.15  # hauteur du caractère / hauteur de la plaque recadrée
    max_height_ratio: float = 0.80
    min_aspect: float = 0.08  # largeur / hauteur du caractère (« 1 » et « I » sont très étroits)
    max_aspect: float = 1.20  # au-delà : cadre, bande, ou 2 caractères collés (W et M vont jusqu'à ~1,1)
    min_area_ratio: float = 0.002  # aire de la boîte du caractère / aire de la plaque
    max_area_ratio: float = 0.15
    min_fill: float = 0.12  # pixels blancs / aire de la boîte (élimine les traits fins en diagonale)
    height_tolerance: float = 0.30  # écart max à la hauteur médiane des candidats (cohérence)


@dataclass
class Segmentation:
    resized: np.ndarray  # plaque agrandie (BGR)
    gray: np.ndarray
    binary_raw: np.ndarray  # binarisée (caractères en blanc), avant morphologie
    binary: np.ndarray  # après ouverture/fermeture
    polarity: str  # "dark_on_light" ou "light_on_dark"
    boxes: list[tuple[int, int, int, int]]  # (x, y, w, h) dans l'ordre de lecture
    lines: int
    chars: list[np.ndarray]  # caractères binaires (blanc sur noir), un par boîte
    rejected: Counter = field(default_factory=Counter)  # nombre de contours écartés par règle
    n_contours: int = 0


# --------------------------------------------------------------------------- #
# 1-3. Agrandissement, gris, binarisation
# --------------------------------------------------------------------------- #
def resize_to_height(img: np.ndarray, height: int = PLATE_HEIGHT) -> np.ndarray:
    """Redimensionne à `height` px de haut en gardant le ratio largeur/hauteur."""
    h, w = img.shape[:2]
    s = height / h
    interp = cv2.INTER_CUBIC if s > 1 else cv2.INTER_AREA
    return cv2.resize(img, (max(1, round(w * s)), height), interpolation=interp)


def to_gray(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img


def binarize(gray: np.ndarray, p: BinarizeParams, polarity: str) -> np.ndarray:
    """Binarise en mettant les caractères en BLANC selon l'hypothèse de `polarity`.

    - dark_on_light : les caractères sont plus sombres que le fond -> pixels sombres = 255 ;
    - light_on_dark : les caractères sont plus clairs que le fond -> pixels clairs = 255.
    """
    src = gray if polarity == "dark_on_light" else 255 - gray  # on se ramène toujours à « caractères sombres »
    if p.method == "otsu":
        if p.blur > 1:
            src = cv2.GaussianBlur(src, (p.blur, p.blur), 0)
        _, b = cv2.threshold(src, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    elif p.method == "adaptive":
        # Pixel blanc si plus sombre que (moyenne gaussienne locale - C).
        b = cv2.adaptiveThreshold(src, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, p.block_size, p.C)
    else:
        raise ValueError(f"Méthode de binarisation inconnue : {p.method}")
    return b


def otsu_threshold(gray: np.ndarray, blur: int = 5) -> float:
    """Seuil choisi par Otsu (utile pour les explications)."""
    g = cv2.GaussianBlur(gray, (blur, blur), 0) if blur > 1 else gray
    t, _ = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return float(t)


# --------------------------------------------------------------------------- #
# 5-6. Contours et filtrage
# --------------------------------------------------------------------------- #
def find_char_boxes(binary: np.ndarray, f: CharFilterParams = CharFilterParams()) -> tuple[list, Counter, int]:
    """Contours -> boîtes (x, y, w, h) des caractères plausibles (non triées).

    Retourne (boîtes, compteur des rejets par règle, nombre de contours examinés).
    """
    cands, rejected, n, _ = find_candidates(binary, f)
    return cands, rejected, n


def find_candidates(binary: np.ndarray, f: CharFilterParams = CharFilterParams(),
                    per_line: bool = False) -> tuple[list, Counter, int, list]:
    """Comme find_char_boxes, mais renvoie aussi les taches trop larges (candidates à une coupe)
    et, si per_line, vérifie la cohérence des hauteurs ligne par ligne."""
    H, W = binary.shape
    contours, hierarchy = cv2.findContours(binary, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    rejected: Counter = Counter()
    cands, wide = [], []
    if hierarchy is None:
        return [], rejected, 0, []
    outer = [c for c, h in zip(contours, hierarchy[0]) if h[3] == -1]  # niveau 1 = contour extérieur d'une tache
    for c in outer:
        x, y, w, h = cv2.boundingRect(c)
        if h < f.min_height_ratio * H:
            rejected["trop petit (hauteur)"] += 1
            continue
        if h > f.max_height_ratio * H:
            rejected["trop grand (hauteur)"] += 1
            continue
        if x <= 0 or y <= 0 or x + w >= W or y + h >= H:
            rejected["touche le bord"] += 1
            continue
        if not (f.min_aspect <= w / h <= f.max_aspect):
            rejected["ratio largeur/hauteur"] += 1
            if w / h > f.max_aspect:
                wide.append((x, y, w, h))
            continue
        area = w * h
        if not (f.min_area_ratio * H * W <= area <= f.max_area_ratio * H * W):
            rejected["aire"] += 1
            continue
        if cv2.countNonZero(binary[y : y + h, x : x + w]) / area < f.min_fill:
            rejected["remplissage"] += 1
            continue
        cands.append((x, y, w, h))

    if per_line:
        kept = line_height_filter(cands, f)
        rejected["hauteur incohérente"] += len(cands) - len(kept)
        cands = kept
    elif len(cands) >= 3:  # cohérence : les caractères d'une plaque ont des hauteurs proches
        med = float(np.median([b[3] for b in cands]))
        kept = [b for b in cands if abs(b[3] - med) <= f.height_tolerance * med]
        rejected["hauteur incohérente"] += len(cands) - len(kept)
        cands = kept

    return cands, rejected, len(outer), wide


LINE_OVERLAP = 0.5  # chevauchement vertical minimal (fraction de la plus petite hauteur) pour « même ligne »


def sort_reading_order(boxes: list) -> tuple[list, int]:
    """Trie par lignes (de haut en bas) puis de gauche à droite. Retourne (boîtes, nb de lignes).

    Deux caractères sont sur la même ligne s'ils se chevauchent verticalement d'au moins
    LINE_OVERLAP x la plus petite hauteur. Les lignes se construisent de proche en proche
    (union-find) : sur une plaque inclinée, chaque caractère chevauche son voisin même si le
    premier et le dernier ne se chevauchent plus, donc la ligne suit la pente.
    """
    if not boxes:
        return [], 0
    rows = sorted(group_lines(boxes), key=lambda ln: np.mean([b[1] + b[3] / 2 for b in ln]))
    ordered = [b for line in rows for b in sorted(line, key=lambda b: b[0])]
    return ordered, len(rows)


def group_lines(boxes: list) -> list[list]:
    """Regroupe les boîtes en lignes (chevauchement vertical >= LINE_OVERLAP, de proche en proche)."""
    parent = list(range(len(boxes)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, (_, yi, _, hi) in enumerate(boxes):
        for j in range(i + 1, len(boxes)):
            _, yj, _, hj = boxes[j]
            overlap = min(yi + hi, yj + hj) - max(yi, yj)
            if overlap >= LINE_OVERLAP * min(hi, hj):
                parent[find(i)] = find(j)
    lines: dict[int, list] = {}
    for i, b in enumerate(boxes):
        lines.setdefault(find(i), []).append(b)
    return list(lines.values())


def extract_chars(binary: np.ndarray, boxes: list, pad: int = 2, rebuilt: list | None = None) -> list[np.ndarray]:
    """Découpe chaque caractère en ne gardant QUE sa tache blanche (les voisins sont effacés).

    Les boîtes `rebuilt` (caractère recollé ou coupé) gardent tous les pixels blancs de la boîte.
    """
    _, labels = cv2.connectedComponents(binary, connectivity=8)
    H, W = binary.shape
    chars = []
    rebuilt = set(rebuilt or [])
    for x, y, w, h in boxes:
        if (x, y, w, h) in rebuilt:
            chars.append(binary[y: y + h, x: x + w].copy())
            continue
        roi = labels[y : y + h, x : x + w]
        lab = Counter(roi[binary[y : y + h, x : x + w] > 0].ravel()).most_common(1)[0][0]
        mask = np.where(labels == lab, 255, 0).astype(np.uint8)
        x0, y0, x1, y1 = max(0, x - pad), max(0, y - pad), min(W, x + w + pad), min(H, y + h + pad)
        chars.append(mask[y0:y1, x0:x1])
    return chars



# --------------------------------------------------------------------------- #
# Améliorations (version 2 de la segmentation) — chacune activable séparément
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class SegOptions:
    """Améliorations de la segmentation, mesurées une par une (docs/explications.md, étape 2e).

    Retenues (version 2) : edge_filter et split_wide. Les autres ont été mesurées et n'aident
    pas sur nos plaques ; elles restent disponibles pour refaire la comparaison (--ablation).
    """

    edge_filter: bool = False  # RETENUE : écarter bande bleue, drapeau, bords de cadre pris pour des « 1 »
    split_wide: bool = False  # RETENUE : séparer deux caractères collés
    deskew: bool = False  # non retenue : redresser une plaque penchée avant de découper
    remove_lines: bool = False  # non retenue : effacer les longs traits du cadre
    merge_split: bool = False  # non retenue : recoller un caractère coupé en deux (M -> « 1 1 »)
    two_lines: bool = False  # non retenue : cohérence des hauteurs ligne par ligne (plaques sur deux lignes)


LEGACY = SegOptions()  # version 1 : celle utilisée au début de l'annotation
SEGMENTATION_VERSIONS = {"1": LEGACY, "2": SegOptions(edge_filter=True, split_wide=True)}
SEGMENTATION_VERSION = "2"  # version actuelle, enregistrée avec chaque annotation (colonne « segmentation »)
DEFAULT_OPTIONS = SEGMENTATION_VERSIONS[SEGMENTATION_VERSION]


def options_for(version: str | int | None) -> SegOptions:
    """Options d'une version de segmentation. Vide = version 1 (annotations faites avant la colonne)."""
    v = str(version or "1")
    if v not in SEGMENTATION_VERSIONS:
        raise ValueError(f"version de segmentation inconnue : {v!r}")
    return SEGMENTATION_VERSIONS[v]


def _median_gap(boxes: list) -> float:
    xs = sorted(boxes)
    gaps = [b[0] - (a[0] + a[2]) for a, b in zip(xs, xs[1:])]
    gaps = [g for g in gaps if g > 0]
    return float(np.median(gaps)) if gaps else max(1.0, 0.2 * float(np.median([b[2] for b in boxes])))


def _sat(hsv: np.ndarray, binary: np.ndarray, b) -> float:
    x, y, w, h = b
    px = hsv[y: y + h, x: x + w][binary[y: y + h, x: x + w] > 0]
    return float(np.median(px[:, 1])) if len(px) else 0.0


def _stroke(dt: np.ndarray, b) -> float:
    x, y, w, h = b
    return 2.0 * float(dt[y: y + h, x: x + w].max())


def _is_edge_artifact(c, others: list, side: int, hsv: np.ndarray, binary: np.ndarray, dt: np.ndarray) -> bool:
    """Le premier ou le dernier « caractère » est-il en fait un morceau de bande, de drapeau ou de cadre ?"""
    x, y, w, h = c
    hs = np.array([b[3] for b in others], float)
    med_h = float(np.median(hs))
    # 1. Couleur : une bande bleue ou un cadre rouge est bien plus saturé que les vrais caractères.
    if w / h < 0.6 and _sat(hsv, binary, c) - np.median([_sat(hsv, binary, b) for b in others]) >= 60:
        return True
    if w / h >= 0.45:  # au-delà, ce n'est pas une simple barre
        return False
    nb = others[0] if side == 0 else others[-1]
    gap = nb[0] - (x + w) if side == 0 else x - (nb[0] + nb[2])
    isolated = gap > 2.0 * _median_gap(others)
    overlapping = gap < 0  # une barre qui chevauche son voisin n'est pas un caractère de la même ligne
    # 2. Alignement : haut et bas comparés à la droite qui passe par les autres caractères (plaque penchée comprise).
    xc = np.array([b[0] + b[2] / 2 for b in others], float)
    tops = np.array([b[1] for b in others], float)
    bots = tops + hs
    if len(others) >= 3 and np.ptp(xc) > 0:
        top_fit, bot_fit = np.polyval(np.polyfit(xc, tops, 1), x + w / 2), np.polyval(np.polyfit(xc, bots, 1), x + w / 2)
    else:
        top_fit, bot_fit = float(np.median(tops)), float(np.median(bots))
    misaligned = max(abs(y - top_fit), abs(y + h - bot_fit)) / med_h >= 0.15 or abs(h / med_h - 1) >= 0.15
    # 3. Épaisseur : un bord de cadre est souvent plus fin que le trait des caractères.
    thin = _stroke(dt, c) < 0.75 * float(np.median([_stroke(dt, b) for b in others]))
    return (isolated or overlapping) and (misaligned or thin)


def drop_edge_artifacts(boxes: list, binary: np.ndarray, resized: np.ndarray, max_per_side: int = 2) -> list:
    """Retire, à gauche puis à droite, les boîtes qui ressemblent à une bande ou à un bord (au plus 2 par côté)."""
    if len(boxes) < 4:
        return boxes
    hsv = cv2.cvtColor(resized, cv2.COLOR_BGR2HSV)
    dt = cv2.distanceTransform(binary, cv2.DIST_L2, 3)
    boxes = sorted(boxes)
    for side in (0, -1):
        for _ in range(max_per_side):
            if len(boxes) < 4:
                break
            cand = boxes[side]
            others = boxes[1:] if side == 0 else boxes[:-1]
            if not _is_edge_artifact(cand, others, side, hsv, binary, dt):
                break
            boxes.remove(cand)
    return boxes


def remove_long_lines(binary: np.ndarray) -> np.ndarray:
    """Efface les traits horizontaux plus longs que 0,6 x H et verticaux plus longs que 0,8 x H (cadre)."""
    H = binary.shape[0]
    horiz = cv2.morphologyEx(binary, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (int(0.6 * H), 1)))
    vert = cv2.morphologyEx(binary, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, int(0.8 * H))))
    lines = cv2.dilate(cv2.bitwise_or(horiz, vert), np.ones((3, 3), np.uint8))
    return cv2.bitwise_and(binary, cv2.bitwise_not(lines))


def _cut_columns(mask: np.ndarray, k: int, med_w: float) -> list[int] | None:
    """Colonnes de coupe pour k morceaux : le minimum de la projection verticale près de chaque
    coupe « régulière ». None si une coupe ne tombe pas dans un vrai creux (colonne presque vide)."""
    proj = (mask > 0).sum(axis=0).astype(float)
    w = mask.shape[1]
    valley = VALLEY_RATIO * float(np.median(proj[proj > 0])) if (proj > 0).any() else 0.0
    cuts = []
    for j in range(1, k):
        c = round(j * w / k)
        lo, hi = max(1, c - int(0.3 * med_w)), min(w - 1, c + int(0.3 * med_w) + 1)
        if hi <= lo:
            return None
        cut = lo + int(np.argmin(proj[lo:hi]))
        if proj[cut] > valley:
            return None
        cuts.append(cut)
    return cuts


VALLEY_RATIO = 0.35  # une coupe est acceptée si la colonne a moins de 35 % de l'encre d'une colonne typique


def split_wide_boxes(binary: np.ndarray, wide: list, cands: list, f: CharFilterParams) -> tuple[list, list]:
    """Coupe les taches de bonne hauteur mais au moins 1,6 fois trop larges (caractères collés).

    On essaie 2, 3 puis 4 morceaux et on garde le premier découpage dont toutes les coupes tombent
    dans un creux ; s'il n'y en a pas, la tache reste entière (ou reste écartée si elle l'était).
    """
    if len(cands) < 3:  # pas assez de caractères pour connaître la largeur normale
        return cands, []
    med_h = float(np.median([b[3] for b in cands]))
    normal = [b for b in cands if b[2] / b[3] >= 0.35] or cands  # largeur médiane sans les « 1 » fins
    med_w = float(np.median([b[2] for b in normal]))
    out, pieces = [], []
    for b in cands + wide:
        x, y, w, h = b
        done = False
        if w >= 1.6 * med_w and abs(h - med_h) <= f.height_tolerance * med_h:
            mask = binary[y: y + h, x: x + w]
            for k in range(2, min(4, round(w / med_w) + 1) + 1):
                cuts = _cut_columns(mask, k, med_w)
                if cuts is None:
                    continue
                parts = []
                for a, z in zip([0] + cuts, cuts + [w]):
                    sub = mask[:, a:z]
                    rows = np.flatnonzero(sub.any(axis=1))
                    if z - a < 2 or len(rows) == 0:
                        break
                    piece = (x + a, y + int(rows[0]), z - a, int(rows[-1] - rows[0] + 1))
                    fill = cv2.countNonZero(binary[piece[1]: piece[1] + piece[3], piece[0]: piece[0] + piece[2]])
                    if (piece[3] < (1 - f.height_tolerance) * med_h or not f.min_aspect <= piece[2] / piece[3] <= f.max_aspect
                            or fill / (piece[2] * piece[3]) < f.min_fill):
                        break
                    parts.append(piece)
                else:
                    out += parts
                    pieces += parts
                    done = True
                    break
        if not done and b in cands:
            out.append(b)
    return out, pieces


def merge_split_boxes(boxes: list) -> tuple[list, list]:
    """Recolle deux boîtes voisines, fines et très proches, dont l'union a la largeur d'un caractère normal."""
    if len(boxes) < 3:
        return boxes, []
    boxes = sorted(boxes)
    normal = [b for b in boxes if b[2] / b[3] >= 0.35] or boxes
    med_w = float(np.median([b[2] for b in normal]))
    gap_ref = _median_gap(boxes)
    out, merged, i = [], [], 0
    while i < len(boxes):
        a = boxes[i]
        if i + 1 < len(boxes):
            b = boxes[i + 1]
            gap = b[0] - (a[0] + a[2])
            same_line = min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]) >= 0.7 * min(a[3], b[3])
            x0, y0 = min(a[0], b[0]), min(a[1], b[1])
            x1, y1 = max(a[0] + a[2], b[0] + b[2]), max(a[1] + a[3], b[1] + b[3])
            if (a[2] / a[3] < 0.35 and b[2] / b[3] < 0.35 and same_line and gap < 0.5 * gap_ref
                    and x1 - x0 <= 1.2 * med_w):
                m = (x0, y0, x1 - x0, y1 - y0)
                out.append(m)
                merged.append(m)
                i += 2
                continue
        out.append(a)
        i += 1
    return out, merged


def line_height_filter(cands: list, f: CharFilterParams) -> list:
    """Cohérence des hauteurs LIGNE PAR LIGNE : une 2e ligne de caractères un peu plus petits est gardée
    si sa hauteur médiane fait au moins 60 % de celle de la plus grande ligne."""
    if len(cands) < 3:
        return cands
    lines = group_lines(cands)
    lines = [ln for ln in lines if len(ln) >= 2] or lines
    tallest = max(float(np.median([b[3] for b in ln])) for ln in lines)
    kept = []
    for ln in lines:
        med = float(np.median([b[3] for b in ln]))
        if med >= 0.6 * tallest:
            kept += [b for b in ln if abs(b[3] - med) <= f.height_tolerance * med]
    return kept


def estimate_skew(boxes: list) -> float:
    """Angle (degrés) de la ligne de texte la plus longue, par régression sur le bas des caractères."""
    if len(boxes) < 3:
        return 0.0
    best = max(group_lines(boxes), key=len)
    if len(best) < 3:
        return 0.0
    xc = np.array([b[0] + b[2] / 2 for b in best], float)
    yb = np.array([b[1] + b[3] for b in best], float)
    yt = np.array([b[1] for b in best], float)
    slope = (np.polyfit(xc, yb, 1)[0] + np.polyfit(xc, yt, 1)[0]) / 2
    return float(np.degrees(np.arctan(slope)))


def rotate(img: np.ndarray, angle: float) -> np.ndarray:
    h, w = img.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    return cv2.warpAffine(img, m, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)

# --------------------------------------------------------------------------- #
# Pipeline complet
# --------------------------------------------------------------------------- #
def segment_plate(
    plate_bgr: np.ndarray,
    bp: BinarizeParams = BinarizeParams(),
    fp: CharFilterParams = CharFilterParams(),
    height: int = PLATE_HEIGHT,
    polarity: str = "auto",
    opts: SegOptions | None = None,
) -> Segmentation:
    """Plaque recadrée (BGR) -> Segmentation (caractères dans l'ordre de lecture).

    polarity="auto" : on essaie les deux hypothèses et on garde celle qui produit le plus de
    caractères plausibles ; à égalité, celle où le blanc occupe le moins de place (les
    caractères couvrent moins de surface que le fond).
    opts : améliorations de la version 2 (None = DEFAULT_OPTIONS ; LEGACY = version 1).
    """
    opts = DEFAULT_OPTIONS if opts is None else opts
    resized = resize_to_height(plate_bgr, height)
    seg = _segment_resized(resized, bp, fp, polarity, opts)
    if opts.deskew:
        angle = estimate_skew(seg.boxes)
        if MIN_SKEW <= abs(angle) <= MAX_SKEW:
            seg2 = _segment_resized(rotate(resized, angle), bp, fp, polarity, opts)
            if len(seg2.boxes) >= len(seg.boxes):
                seg = seg2
    return seg


MIN_SKEW, MAX_SKEW = 3.0, 30.0  # redresser seulement entre 3° et 30° d'inclinaison


def _segment_resized(resized: np.ndarray, bp: BinarizeParams, fp: CharFilterParams, polarity: str,
                     opts: SegOptions) -> Segmentation:
    gray = to_gray(resized)
    options = ["dark_on_light", "light_on_dark"] if polarity == "auto" else [polarity]
    best = None
    for pol in options:
        raw = binarize(gray, bp, pol)
        clean = open_close(raw, bp.morph_kernel)
        if opts.remove_lines:
            clean = remove_long_lines(clean)
        boxes, rejected, n, wide = find_candidates(clean, fp, per_line=opts.two_lines)
        rebuilt = []
        if opts.split_wide:
            boxes, pieces = split_wide_boxes(clean, wide, boxes, fp)
            rebuilt += pieces
        if opts.merge_split:
            boxes, merged = merge_split_boxes(boxes)
            rebuilt += merged
        if opts.edge_filter:
            boxes = drop_edge_artifacts(boxes, clean, resized)
        key = (len(boxes), -cv2.countNonZero(clean))
        if best is None or key > best[0]:
            best = (key, pol, raw, clean, boxes, rejected, n, rebuilt)
    _, pol, raw, clean, boxes, rejected, n, rebuilt = best
    ordered, n_lines = sort_reading_order(boxes)
    return Segmentation(resized, gray, raw, clean, pol, ordered, n_lines, extract_chars(clean, ordered, rebuilt=rebuilt),
                        rejected, n)


def segment_characters(plate_bgr: np.ndarray, **kw) -> list[np.ndarray]:
    """Raccourci : plaque -> liste d'images de caractères (blanc sur noir), dans l'ordre de lecture."""
    return segment_plate(plate_bgr, **kw).chars


# --------------------------------------------------------------------------- #
# Évaluation sur l'échantillon de référence
# --------------------------------------------------------------------------- #
def load_reference(path: Path = REFERENCE_CSV) -> list[dict]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def evaluate_reference(bp: BinarizeParams, fp: CharFilterParams = CharFilterParams(), height: int = PLATE_HEIGHT,
                       polarity: str = "auto", ref: list[dict] | None = None) -> dict:
    ref = ref or load_reference()
    exact = near = pol_ok = 0
    errs = []
    for r in ref:
        seg = segment_plate(cv2.imread(str(PLATES_DIR / r["crop"])), bp, fp, height, polarity)
        n, expected = len(seg.boxes), int(r["n_chars"])
        errs.append(n - expected)
        exact += n == expected
        near += abs(n - expected) <= 1
        pol_ok += seg.polarity == r["polarity"]
    k = len(ref)
    return {
        "exact_pct": round(100 * exact / k, 1), "within1_pct": round(100 * near / k, 1),
        "mae": round(float(np.mean(np.abs(errs))), 2), "bias": round(float(np.mean(errs)), 2),
        "polarity_pct": round(100 * pol_ok / k, 1), "n": k,
    }


def compare_methods() -> list[dict]:
    """Grille de comparaison sur l'échantillon de référence : hauteur x binarisation x morphologie.

    Le bloc adaptatif est exprimé en fraction de la hauteur, pour que la comparaison entre
    hauteurs soit équitable (un bloc de 51 px n'a pas le même sens à 100 px et à 200 px).
    """
    ref = load_reference()
    configs = []
    for h in (100, 150, 200):
        for mk in (3, 1):
            for blur in (0, 5):
                configs.append((f"Otsu{' + flou 5x5' if blur else ''}", h, mk, BinarizeParams("otsu", blur=blur, morph_kernel=mk)))
            for frac in (0.25, 0.35, 0.5):
                bs = int(h * frac) | 1
                for C in (5, 10, 15):
                    configs.append((f"Adaptatif bloc {bs} (={frac:.2f}xH), C={C}", h, mk,
                                    BinarizeParams("adaptive", block_size=bs, C=C, morph_kernel=mk)))
    rows = []
    for name, h, mk, bp in tqdm(configs, desc="comparaison"):
        rows.append({"config": name, "height": h, "morph": mk, **evaluate_reference(bp, height=h, ref=ref)})
    rows.sort(key=lambda r: (-r["exact_pct"], -r["within1_pct"], r["mae"]))
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    (OUTPUTS_DIR / "segmentation_comparison.json").write_text(json.dumps(rows, indent=1, ensure_ascii=False))
    print(f"\n{'configuration':38s} {'H':>4s} {'morpho':>6s} {'exact':>6s} {'±1':>6s} {'MAE':>5s} {'biais':>6s} {'polar.':>6s}")
    best_otsu = [r for r in rows if r["config"].startswith("Otsu")][:4]
    for r in rows[:12] + [{"config": "..."}] + best_otsu:
        if r["config"] == "...":
            print("... meilleurs réglages Otsu :")
            continue
        print(f"{r['config']:38s} {r['height']:4d} {r['morph']:>4d}x{r['morph']} {r['exact_pct']:6.1f} {r['within1_pct']:6.1f} "
              f"{r['mae']:5.2f} {r['bias']:6.2f} {r['polarity_pct']:6.1f}")
    print(f"\n{len(rows)} configurations, n = {rows[0]['n']} plaques de référence -> {OUTPUTS_DIR / 'segmentation_comparison.json'}")
    return rows


# --------------------------------------------------------------------------- #
# Figures
# --------------------------------------------------------------------------- #
def _draw_boxes(seg: Segmentation, color=(0, 0, 255)) -> np.ndarray:
    vis = seg.resized.copy()
    for i, (x, y, w, h) in enumerate(seg.boxes):
        cv2.rectangle(vis, (x, y), (x + w, y + h), color, 1)
        cv2.putText(vis, str(i), (x, max(9, y - 2)), cv2.FONT_HERSHEY_SIMPLEX, 0.3, color, 1)
    return vis


def figure_steps(plate_path: Path, bp: BinarizeParams = BinarizeParams(), out: Path | None = None) -> Path:
    """Figure pédagogique : chaque étape sur une plaque, avec l'avant/après morphologie."""
    seg = segment_plate(cv2.imread(str(plate_path)), bp)
    n_before = cv2.connectedComponents(seg.binary_raw)[0] - 1
    n_after = cv2.connectedComponents(seg.binary)[0] - 1
    opened = opening(seg.binary_raw, bp.morph_kernel) if bp.morph_kernel > 1 else seg.binary_raw
    n_open = cv2.connectedComponents(opened)[0] - 1
    panels = [
        (cv2.cvtColor(seg.resized, cv2.COLOR_BGR2RGB), f"1. agrandie à {seg.resized.shape[0]} px de haut ({seg.resized.shape[1]}x{seg.resized.shape[0]})"),
        (seg.gray, "2. niveaux de gris"),
        (seg.binary_raw, f"3. binarisée ({bp.method}, polarité {seg.polarity}) : {n_before} taches blanches"),
        (opened, f"4a. après ouverture {bp.morph_kernel}x{bp.morph_kernel} : {n_open} taches"),
        (seg.binary, f"4b. après fermeture : {n_after} taches"),
        (cv2.cvtColor(_draw_boxes(seg), cv2.COLOR_BGR2RGB), f"5-6. {seg.n_contours} contours -> {len(seg.boxes)} caractères"),
    ]
    fig, axes = plt.subplots(len(panels) + 1, 1, figsize=(8, 2.0 * (len(panels) + 1)))
    for ax, (im, title) in zip(axes, panels):
        ax.imshow(im, cmap="gray" if im.ndim == 2 else None)
        ax.set_title(title, fontsize=9)
        ax.axis("off")
    strip = _char_strip(seg.chars)
    axes[-1].imshow(strip, cmap="gray")
    axes[-1].set_title("7. caractères extraits, triés de gauche à droite", fontsize=9)
    axes[-1].axis("off")
    rej = ", ".join(f"{k} : {v}" for k, v in seg.rejected.most_common())
    fig.suptitle(f"{plate_path.name} — contours rejetés : {rej or 'aucun'}", fontsize=8)
    fig.tight_layout()
    out = out or OUTPUTS_DIR / f"segmentation_steps_{plate_path.stem}.png"
    fig.savefig(out, dpi=120)
    plt.close(fig)
    return out


def _char_strip(chars: list[np.ndarray], size: int = 40) -> np.ndarray:
    if not chars:
        return np.zeros((size, size), np.uint8)
    tiles = []
    for c in chars:
        s = size / max(c.shape)
        r = cv2.resize(c, (max(1, int(c.shape[1] * s)), max(1, int(c.shape[0] * s))), interpolation=cv2.INTER_AREA)
        t = np.zeros((size, size), np.uint8)
        y0, x0 = (size - r.shape[0]) // 2, (size - r.shape[1]) // 2
        t[y0 : y0 + r.shape[0], x0 : x0 + r.shape[1]] = r
        tiles.append(np.pad(t, 2, constant_values=128))
    return np.hstack(tiles)


def reference_galleries(bp: BinarizeParams = BinarizeParams(), n: int = 8) -> dict:
    """Galeries réussites / échecs sur l'échantillon de référence (nombre de caractères connu)."""
    ok, ko = [], []
    for r in load_reference():
        seg = segment_plate(cv2.imread(str(PLATES_DIR / r["crop"])), bp)
        rec = (r, seg)
        (ok if len(seg.boxes) == int(r["n_chars"]) else ko).append(rec)
    for name, recs in (("success", ok[:n]), ("failures", ko[: 2 * n])):
        if not recs:
            continue
        fig, axes = plt.subplots(len(recs), 3, figsize=(13, 1.7 * len(recs)), gridspec_kw={"width_ratios": [3, 3, 3]})
        axes = np.atleast_2d(axes)
        for row, (r, seg) in zip(axes, recs):
            row[0].imshow(cv2.cvtColor(_draw_boxes(seg), cv2.COLOR_BGR2RGB))
            row[0].set_title(f"{r['crop']} « {r['text']} » : {len(seg.boxes)}/{r['n_chars']} car.", fontsize=8)
            row[1].imshow(seg.binary, cmap="gray")
            row[1].set_title(f"binaire après morpho ({seg.polarity}, vrai : {r['polarity']})", fontsize=8)
            row[2].imshow(_char_strip(seg.chars), cmap="gray")
            row[2].set_title("caractères extraits", fontsize=8)
            for ax in row:
                ax.axis("off")
        fig.tight_layout()
        fig.savefig(OUTPUTS_DIR / f"segmentation_{name}.png", dpi=100)
        plt.close(fig)
    print(f"[gal] référence : {len(ok)} réussies / {len(ok) + len(ko)} ; échecs : "
          + ", ".join(f"{r['crop']}({len(s.boxes)}/{r['n_chars']})" for r, s in ko))
    return {"ok": [r["crop"] for r, _ in ok], "ko": [(r["crop"], len(s.boxes), int(r["n_chars"])) for r, s in ko]}


# --------------------------------------------------------------------------- #
# Segmentation de tout le dossier + statistiques
# --------------------------------------------------------------------------- #
def segment_folder(in_dir: Path = PLATES_DIR, out_dir: Path = SEGMENTED_DIR, bp: BinarizeParams = BinarizeParams()) -> dict:
    if out_dir.exists():
        shutil.rmtree(out_dir)  # dossier entièrement généré par ce script
    out_dir.mkdir(parents=True)
    report, counts, polarities, lines = {}, [], Counter(), Counter()
    for p in tqdm(sorted(in_dir.glob("*.png")), desc="segmentation"):
        seg = segment_plate(cv2.imread(str(p)), bp)
        d = out_dir / p.stem
        d.mkdir()
        for i, c in enumerate(seg.chars):
            cv2.imwrite(str(d / f"{i:02d}.png"), c)
        report[p.name] = {"n_chars": len(seg.boxes), "polarity": seg.polarity, "lines": seg.lines,
                          "boxes_xywh_h100": [list(map(int, b)) for b in seg.boxes],
                          "rejected": dict(seg.rejected)}
        counts.append(len(seg.boxes))
        polarities[seg.polarity] += 1
        lines[seg.lines] += 1
    hist = Counter(counts)
    summary = {
        "plates": len(counts), "chars_saved": int(sum(counts)), "binarize": bp.__dict__, "height": PLATE_HEIGHT,
        "count_hist": {int(k): hist[k] for k in sorted(hist)},
        "pct_4_to_10_chars": round(100 * np.mean([4 <= c <= 10 for c in counts]), 1),
        "pct_0_chars": round(100 * np.mean([c == 0 for c in counts]), 1),
        "polarity": dict(polarities), "lines": {int(k): v for k, v in lines.items()},
    }
    (CHARS_DIR / "segmentation.json").write_text(json.dumps({"summary": summary, "plates": report}, indent=1, ensure_ascii=False))
    _count_histogram(counts)
    print("[ok] " + json.dumps(summary, ensure_ascii=False))
    return summary


def _count_histogram(counts: list[int]) -> None:
    fig, ax = plt.subplots(figsize=(8, 3.5))
    bins = np.arange(0, max(counts + [12]) + 2) - 0.5
    ax.hist(counts, bins=bins, color="#4C72B0", edgecolor="white")
    ax.axvspan(3.5, 10.5, color="#55A868", alpha=0.12, label="plage plausible (4 à 10)")
    ax.set_xlabel("nombre de caractères trouvés par plaque")
    ax.set_ylabel("nombre de plaques")
    ax.set_title(f"Distribution du nombre de caractères segmentés ({len(counts)} plaques)")
    ax.legend(frameon=False)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUTPUTS_DIR / "segmentation_count_hist.png", dpi=120)
    plt.close(fig)


def ablation() -> list[dict]:
    """Mesure chaque amélioration de la version 2, seule puis combinée : nombre de plaques dont le
    nombre de caractères découpés est exact, sur la référence (43) et sur les plaques provisoires
    valides (copies exclues, si annotations/plates_provisional.csv existe)."""
    from dataclasses import replace
    sets = {"reference": [(r["crop"], int(r["n_chars"])) for r in load_reference()]}
    prov = ROOT / "annotations" / "plates_provisional.csv"
    if prov.exists():
        with open(prov, newline="", encoding="utf-8") as f:
            sets["provisoires"] = [(r["crop"], len(r["texte"])) for r in csv.DictReader(f)
                                   if r["statut"] == "valide" and not r["copie_de"]]
    imgs = {c: cv2.imread(str(PLATES_DIR / c)) for s_ in sets.values() for c, _ in s_}
    v2 = SEGMENTATION_VERSIONS["2"]
    configs = [("version 1", LEGACY)]
    configs += [(f"v1 + {name}", replace(LEGACY, **{name: True}))
                for name in ("edge_filter", "split_wide", "deskew", "remove_lines", "merge_split", "two_lines")]
    configs += [("version 2 (edge_filter + split_wide)", v2), ("v2 + deskew", replace(v2, deskew=True)),
                ("v2 + two_lines", replace(v2, two_lines=True))]
    base = {c: len(segment_plate(imgs[c], opts=LEGACY).boxes) for c in imgs}
    rows = []
    for name, opts in tqdm(configs, desc="ablation"):
        k = {c: len(segment_plate(imgs[c], opts=opts).boxes) for c in imgs}
        row = {"config": name}
        for sname, items in sets.items():
            row[sname] = {"exactes": sum(k[c] == n for c, n in items), "n": len(items),
                          "gagnees": sum(k[c] == n != base[c] for c, n in items),
                          "perdues": sum(base[c] == n != k[c] for c, n in items)}
        rows.append(row)
    print(f"\n{'configuration':38s}" + "".join(f"{s_:>26s}" for s_ in sets))
    for r in rows:
        print(f"{r['config']:38s}" + "".join(
            f"{r[s_]['exactes']:>8d}/{r[s_]['n']:<3d}(+{r[s_]['gagnees']:<2d} -{r[s_]['perdues']:<2d})      " for s_ in sets))
    (OUTPUTS_DIR / "segmentation_ablation.json").write_text(json.dumps(rows, indent=1, ensure_ascii=False))
    return rows


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--plate", type=Path, help="Figure étape par étape pour une plaque.")
    p.add_argument("--compare", action="store_true", help="Compare les binarisations sur la référence.")
    p.add_argument("--ablation", action="store_true", help="Mesure chaque amélioration de la version 2.")
    p.add_argument("--method", choices=["otsu", "adaptive"], default=BinarizeParams.method)
    p.add_argument("--block-size", type=int, default=BinarizeParams.block_size)
    p.add_argument("--C", type=int, default=BinarizeParams.C)
    a = p.parse_args(argv)
    bp = BinarizeParams(a.method, block_size=a.block_size, C=a.C)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    if a.compare:
        compare_methods()
    elif a.ablation:
        ablation()
    elif a.plate:
        print(f"[ok] {figure_steps(a.plate, bp)}")
    else:
        segment_folder(bp=bp)
        reference_galleries(bp)
        print(f"[ok] {figure_steps(PLATES_DIR / 'Cars0_0.png', bp)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
