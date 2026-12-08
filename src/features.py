"""Phase 3a — Normalisation des caractères et extraction de caractéristiques.

Chaque caractère découpé (masque blanc sur noir, voir segment_chars.extract_chars) est :
    1. recadré au plus près de ses pixels blancs ;
    2. placé au centre d'un carré noir (marge de 10 % de chaque côté) : ses PROPORTIONS
       sont gardées, un « 1 » reste fin au lieu d'être étiré en pavé ;
    3. réduit en CHAR_SIZE x CHAR_SIZE (20x20) avec INTER_AREA (moyenne des pixels).

Deux familles de caractéristiques (« features ») :
    - pixels bruts : les 20x20 = 400 valeurs de gris divisées par 255 (dans [0, 1]) ;
    - HOG : histogrammes d'orientations du gradient, 4x4 cellules de 5x5 px,
      9 orientations, blocs de 2x2 cellules -> 3 x 3 blocs x 4 cellules x 9 = 324 valeurs.

Figure explicative de HOG :
    python -m src.features --figure      # -> docs/images/hog_example.png
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
from skimage.feature import hog

from src.paths import CHARS_DIR, ROOT

CHAR_SIZE = 20
MARGIN = 0.10           # marge autour du caractère, en fraction de son plus grand côté
HOG_ORIENTATIONS = 9
HOG_CELLS = 4           # cellules par côté : 20 px / 4 = 5 px par cellule
HOG_BLOCK = (2, 2)
FEATURE_KINDS = ("raw", "hog")


def normalize_char(mask: np.ndarray, size: int = CHAR_SIZE, margin: float = MARGIN) -> np.ndarray:
    """Masque de caractère (blanc sur noir, taille quelconque) -> image size x size uint8, ratio conservé."""
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return np.zeros((size, size), np.uint8)
    crop = mask[ys.min(): ys.max() + 1, xs.min(): xs.max() + 1]
    h, w = crop.shape
    side = int(round(max(h, w) * (1 + 2 * margin)))
    canvas = np.zeros((side, side), np.uint8)
    y0, x0 = (side - h) // 2, (side - w) // 2
    canvas[y0: y0 + h, x0: x0 + w] = crop
    return cv2.resize(canvas, (size, size), interpolation=cv2.INTER_AREA)


def raw_pixel_features(chars: np.ndarray) -> np.ndarray:
    """(n, size, size) uint8 -> (n, size*size) float32 dans [0, 1]."""
    chars = np.asarray(chars)
    return chars.reshape(len(chars), -1).astype(np.float32) / 255.0


def hog_params(size: int = CHAR_SIZE) -> dict:
    cell = size // HOG_CELLS
    return {"orientations": HOG_ORIENTATIONS, "pixels_per_cell": (cell, cell),
            "cells_per_block": HOG_BLOCK, "block_norm": "L2-Hys"}


def hog_features(chars: np.ndarray) -> np.ndarray:
    """(n, size, size) uint8 -> (n, d) float32 (d = 324 pour 20x20)."""
    chars = np.asarray(chars)
    params = hog_params(chars.shape[1])
    return np.stack([hog(c.astype(np.float32) / 255.0, **params) for c in chars]).astype(np.float32)


def extract_features(chars: np.ndarray, kind: str) -> np.ndarray:
    if kind == "raw":
        return raw_pixel_features(chars)
    if kind == "hog":
        return hog_features(chars)
    raise ValueError(f"kind doit être dans {FEATURE_KINDS}, pas {kind!r}")


# --------------------------------------------------------------------------- #
# Figure explicative
# --------------------------------------------------------------------------- #
def hog_figure(dataset: Path, out: Path, labels: tuple[str, ...] = ("7", "A", "0")) -> Path:
    """Pour quelques caractères : image 20x20 + grille des cellules, gradients, histogrammes HOG."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    d = np.load(dataset)
    X, y = d["X"], d["y"]
    picks = [(lab, X[np.flatnonzero(y == lab)[0]]) for lab in labels if (y == lab).any()]
    if not picks:
        raise SystemExit(f"aucun des caractères {labels} dans {dataset}")
    size = X.shape[1]
    cell = size // HOG_CELLS
    fig, axes = plt.subplots(len(picks), 3, figsize=(9, 3.1 * len(picks)))
    axes = np.atleast_2d(axes)
    for row, (lab, img) in zip(axes, picks):
        f = img.astype(np.float32) / 255.0
        gx, gy = cv2.Sobel(f, cv2.CV_32F, 1, 0, ksize=1), cv2.Sobel(f, cv2.CV_32F, 0, 1, ksize=1)
        mag = np.hypot(gx, gy)

        row[0].imshow(img, cmap="gray", vmin=0, vmax=255)
        for k in range(1, HOG_CELLS):
            row[0].axhline(k * cell - 0.5, color="#f47230", lw=1)
            row[0].axvline(k * cell - 0.5, color="#f47230", lw=1)
        row[0].set_title(f"« {lab} » en {size}x{size}\n{HOG_CELLS}x{HOG_CELLS} cellules de {cell}x{cell} px", fontsize=10)

        row[1].imshow(img, cmap="gray", vmin=0, vmax=255, alpha=0.35)
        yy, xx = np.nonzero(mag > 0.15)
        # flèche = direction du gradient (du sombre vers le clair) ; l'axe y de l'image descend
        row[1].quiver(xx, yy, gx[yy, xx], -gy[yy, xx], color="#257de0", angles="xy", scale=8, width=0.008)
        row[1].set_title("gradients : direction du\npassage sombre -> clair", fontsize=10)

        # Histogramme de chaque cellule : 9 traits (0°, 20°, ... 160°), longueur = somme des
        # intensités de gradient de cette orientation. Le trait est tracé le long du BORD
        # (perpendiculaire au gradient) : on « voit » ainsi la forme du caractère.
        ang = (np.degrees(np.arctan2(gy, gx)) % 180.0)
        bins = np.minimum((ang / (180.0 / HOG_ORIENTATIONS)).astype(int), HOG_ORIENTATIONS - 1)
        row[2].set_facecolor("black")
        row[2].set_xlim(-0.5, size - 0.5); row[2].set_ylim(size - 0.5, -0.5); row[2].set_aspect("equal")
        hists = np.zeros((HOG_CELLS, HOG_CELLS, HOG_ORIENTATIONS))
        for cy in range(HOG_CELLS):
            for cx in range(HOG_CELLS):
                sl = np.s_[cy * cell:(cy + 1) * cell, cx * cell:(cx + 1) * cell]
                hists[cy, cx] = np.bincount(bins[sl].ravel(), weights=mag[sl].ravel(), minlength=HOG_ORIENTATIONS)
        top = hists.max() or 1.0
        for cy in range(HOG_CELLS):
            for cx in range(HOG_CELLS):
                xc, yc = cx * cell + (cell - 1) / 2, cy * cell + (cell - 1) / 2
                for b, v in enumerate(hists[cy, cx]):
                    if v <= 0:
                        continue
                    theta = np.radians(b * 180.0 / HOG_ORIENTATIONS + 10 + 90)  # bord = gradient + 90°
                    half = 0.48 * cell * v / top
                    dx, dy = half * np.cos(theta), -half * np.sin(theta)
                    row[2].plot([xc - dx, xc + dx], [yc - dy, yc + dy], color="white", lw=1.6,
                                alpha=0.35 + 0.65 * v / top)
        for k in range(1, HOG_CELLS):
            row[2].axhline(k * cell - 0.5, color="#f47230", lw=0.6)
            row[2].axvline(k * cell - 0.5, color="#f47230", lw=0.6)
        row[2].set_title("HOG : 1 histogramme de 9 orientations\npar cellule (trait long = bord fréquent)", fontsize=10)
        for a in row:
            a.set_xticks([]); a.set_yticks([])
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=110)
    plt.close(fig)
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--figure", action="store_true", help="Figure explicative de HOG.")
    p.add_argument("--dataset", type=Path, default=CHARS_DIR / "dataset_annotations.npz")
    p.add_argument("--out", type=Path, default=ROOT / "docs" / "images" / "hog_example.png")
    a = p.parse_args(argv)
    if a.figure:
        print(f"[ok] {hog_figure(a.dataset, a.out)}")
    else:
        p.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
