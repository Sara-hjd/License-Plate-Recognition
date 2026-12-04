"""Phase 1 — Prétraitement des images.

Opérations imposées par le sujet :
    1. redimensionnement en 320x320 ;
    2. opérations morphologiques d'ouverture puis de fermeture (OpenCV).

Où appliquer la morphologie ? (choix validé, mesures dans docs/explications.md)
    - Images 320x320 pour YOLO : DÉSACTIVÉE par défaut (YOLO_MORPH_KERNEL = 1). À 320 px,
      une plaque fait ~20 px de haut et un trait de caractère 1 à 2 px : un noyau 3x3 efface
      ces traits (la netteté de la plaque tombe à ~32 %), alors que ce sont justement les
      indices visuels qui aident YOLO à reconnaître une plaque.
    - Plaque recadrée en pleine résolution, APRÈS binarisation : c'est là que l'ouverture
      (retirer les petits points parasites) et la fermeture (reboucher les caractères
      coupés) servent vraiment, juste avant la segmentation (PLATE_MORPH_KERNEL = 3).

Deux modes de redimensionnement sont proposés :
    - "letterbox" (défaut) : on conserve le ratio largeur/hauteur et on complète avec
      des bandes grises (valeur 114, comme ultralytics). Les caractères de la plaque ne
      sont pas déformés, ce qui compte pour le filtrage par ratio hauteur/largeur à
      l'étape de segmentation.
    - "stretch" : redimensionnement direct en 320x320, avec déformation.

Chaque redimensionnement renvoie un `ResizeMeta` qui permet de passer des coordonnées
de l'image originale aux coordonnées 320x320, et inversement. L'inverse sert à
l'inférence : on détecte la plaque à 320x320, puis on la recadre dans l'image
originale en pleine résolution, plus lisible pour la segmentation des caractères.

Usage en ligne de commande (prétraite un dossier d'images, pour inspection visuelle) :
    python -m src.preprocessing --input data/raw/images --output outputs/preprocessed --limit 10
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np

DEFAULT_SIZE = 320
PAD_VALUE = 114
YOLO_MORPH_KERNEL = 1  # 1 = identité : pas de morphologie sur les images 320x320 de YOLO
PLATE_MORPH_KERNEL = 3  # pour la plaque binarisée en pleine résolution (segmentation)
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp"}


# --------------------------------------------------------------------------- #
# Chargement
# --------------------------------------------------------------------------- #
def load_image(path: str | Path) -> np.ndarray:
    """Charge une image en BGR uint8 (3 canaux), y compris les PNG avec canal alpha ou en niveaux de gris."""
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(f"Impossible de lire l'image : {path}")
    if img.dtype != np.uint8:  # PNG 16 bits éventuels
        img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    elif img.shape[2] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    return img


# --------------------------------------------------------------------------- #
# Redimensionnement
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class ResizeMeta:
    """Paramètres de la transformation original -> image redimensionnée.

    x_new = x_orig * scale_x + pad_x
    y_new = y_orig * scale_y + pad_y
    """

    orig_w: int
    orig_h: int
    new_w: int  # taille finale (ex. 320)
    new_h: int
    scale_x: float
    scale_y: float
    pad_x: int
    pad_y: int
    mode: str

    def to_dict(self) -> dict:
        return asdict(self)


def resize_image(
    img: np.ndarray, size: int | tuple[int, int] = DEFAULT_SIZE, mode: str = "letterbox"
) -> tuple[np.ndarray, ResizeMeta]:
    """Redimensionne `img` en `size` (int -> carré). Retourne (image, meta)."""
    target_w, target_h = (size, size) if isinstance(size, int) else size
    h, w = img.shape[:2]

    if mode == "stretch":
        sx, sy = target_w / w, target_h / h
        interp = cv2.INTER_AREA if (sx < 1 and sy < 1) else cv2.INTER_LINEAR
        out = cv2.resize(img, (target_w, target_h), interpolation=interp)
        return out, ResizeMeta(w, h, target_w, target_h, sx, sy, 0, 0, mode)

    if mode == "letterbox":
        s = min(target_w / w, target_h / h)
        rw, rh = max(1, round(w * s)), max(1, round(h * s))
        interp = cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR
        resized = cv2.resize(img, (rw, rh), interpolation=interp)
        pad_x, pad_y = (target_w - rw) // 2, (target_h - rh) // 2
        out = np.full((target_h, target_w) + img.shape[2:], PAD_VALUE, dtype=img.dtype)
        out[pad_y : pad_y + rh, pad_x : pad_x + rw] = resized
        # Échelles effectives (après arrondi) pour une correspondance exacte des pixels.
        return out, ResizeMeta(w, h, target_w, target_h, rw / w, rh / h, pad_x, pad_y, mode)

    raise ValueError(f"Mode de redimensionnement inconnu : {mode!r} (attendu 'letterbox' ou 'stretch')")


def transform_boxes(boxes: np.ndarray, meta: ResizeMeta) -> np.ndarray:
    """Boîtes (N, 4) [xmin, ymin, xmax, ymax] : coordonnées originales -> coordonnées redimensionnées."""
    b = np.asarray(boxes, dtype=np.float64).reshape(-1, 4).copy()
    b[:, [0, 2]] = b[:, [0, 2]] * meta.scale_x + meta.pad_x
    b[:, [1, 3]] = b[:, [1, 3]] * meta.scale_y + meta.pad_y
    return b


def inverse_transform_boxes(boxes: np.ndarray, meta: ResizeMeta) -> np.ndarray:
    """Boîtes (N, 4) : coordonnées redimensionnées -> coordonnées de l'image originale (bornées)."""
    b = np.asarray(boxes, dtype=np.float64).reshape(-1, 4).copy()
    b[:, [0, 2]] = (b[:, [0, 2]] - meta.pad_x) / meta.scale_x
    b[:, [1, 3]] = (b[:, [1, 3]] - meta.pad_y) / meta.scale_y
    b[:, [0, 2]] = b[:, [0, 2]].clip(0, meta.orig_w)
    b[:, [1, 3]] = b[:, [1, 3]].clip(0, meta.orig_h)
    return b


# --------------------------------------------------------------------------- #
# Morphologie
# --------------------------------------------------------------------------- #
_KERNEL_SHAPES = {"rect": cv2.MORPH_RECT, "ellipse": cv2.MORPH_ELLIPSE, "cross": cv2.MORPH_CROSS}


def make_kernel(size: int = 3, shape: str = "rect") -> np.ndarray:
    """Élément structurant carré de côté `size` (rect, ellipse ou cross).

    La taille doit être impaire : avec un noyau pair (2x2, 4x4), le centre tombe entre deux
    pixels et OpenCV décale l'image (de 2 px pour une ouverture+fermeture 2x2), ce qui
    désaligne l'image et ses boîtes.
    """
    if size < 1 or size % 2 == 0:
        raise ValueError(f"La taille du noyau doit être impaire et >= 1 (reçu {size})")
    return cv2.getStructuringElement(_KERNEL_SHAPES[shape], (size, size))


def opening(img: np.ndarray, kernel_size: int = 3, shape: str = "rect", iterations: int = 1) -> np.ndarray:
    """Ouverture (érosion puis dilatation) : supprime les petits éléments clairs (bruit « sel »)."""
    return cv2.morphologyEx(img, cv2.MORPH_OPEN, make_kernel(kernel_size, shape), iterations=iterations)


def closing(img: np.ndarray, kernel_size: int = 3, shape: str = "rect", iterations: int = 1) -> np.ndarray:
    """Fermeture (dilatation puis érosion) : bouche les petits trous sombres (bruit « poivre »)."""
    return cv2.morphologyEx(img, cv2.MORPH_CLOSE, make_kernel(kernel_size, shape), iterations=iterations)


def open_close(img: np.ndarray, kernel_size: int = 3, shape: str = "rect", iterations: int = 1) -> np.ndarray:
    """Ouverture puis fermeture. Fonctionne sur une image couleur (canal par canal) ou en niveaux de gris.

    `kernel_size <= 1` désactive l'opération (un noyau 1x1 est l'identité).
    `iterations` > 1 revient à utiliser un noyau plus grand.
    """
    if kernel_size <= 1:
        return img
    return closing(opening(img, kernel_size, shape, iterations), kernel_size, shape, iterations)


# --------------------------------------------------------------------------- #
# Pipeline complet
# --------------------------------------------------------------------------- #
def preprocess_image(
    img: np.ndarray,
    size: int = DEFAULT_SIZE,
    resize_mode: str = "letterbox",
    morph_kernel: int = YOLO_MORPH_KERNEL,
    morph_shape: str = "rect",
) -> tuple[np.ndarray, ResizeMeta]:
    """Prétraitement de la phase 1 : redimensionnement en `size`x`size`, puis ouverture et fermeture
    (désactivées par défaut à cette résolution, voir l'en-tête du module).

    C'est la même fonction qui sert à la création du dataset YOLO et à l'inférence,
    ce qui garantit la cohérence entre l'entraînement et la prédiction.
    """
    resized, meta = resize_image(img, size, resize_mode)
    return open_close(resized, morph_kernel, morph_shape), meta


def _cli() -> None:
    p = argparse.ArgumentParser(description="Prétraite un dossier d'images (resize + ouverture/fermeture).")
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--size", type=int, default=DEFAULT_SIZE)
    p.add_argument("--resize-mode", choices=["letterbox", "stretch"], default="letterbox")
    p.add_argument("--morph-kernel", type=int, default=YOLO_MORPH_KERNEL, help="Taille impaire du noyau (1 = désactivé).")
    p.add_argument("--morph-shape", choices=list(_KERNEL_SHAPES), default="rect")
    p.add_argument("--limit", type=int, default=0, help="Nombre max d'images (0 = toutes).")
    a = p.parse_args()

    paths = sorted(q for q in a.input.iterdir() if q.suffix.lower() in IMAGE_EXTS)
    if a.limit:
        paths = paths[: a.limit]
    a.output.mkdir(parents=True, exist_ok=True)
    for q in paths:
        out, _ = preprocess_image(load_image(q), a.size, a.resize_mode, a.morph_kernel, a.morph_shape)
        cv2.imwrite(str(a.output / f"{q.stem}.png"), out)
    print(f"{len(paths)} images prétraitées -> {a.output}")


if __name__ == "__main__":
    _cli()
