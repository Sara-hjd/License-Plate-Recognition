"""Phase 3 — Compléter les classes rares : augmentation de données et caractères synthétiques.

Utilisé UNIQUEMENT pour l'entraînement : le test (et chaque pli de validation de la
validation croisée) ne contient que de vrais caractères.

1. Augmentation (augment_char) : à partir d'un vrai caractère 20x20, on fabrique une
   variante plausible :
       - rotation de -7° à +7° (plaque légèrement penchée),
       - échelle de 0,90 à 1,10 et décalage de -1 à +1 px (découpage un peu différent),
       - trait épaissi ou aminci (dilatation / érosion 3x3 sur l'image agrandie x3),
   On complète chaque classe jusqu'à AUG_TARGET exemples (vrais + augmentés), en
   tournant sur les vrais exemples de la classe.

2. Caractères synthétiques (synth_chars) : chaque caractère 0-9 / A-Z est dessiné en
   blanc sur noir avec des polices proches des plaques (DIN, Arial Narrow, Bahnschrift...
   selon la machine ; à défaut, les polices intégrées d'OpenCV) ; puis
   normalisé exactement comme un vrai caractère et augmenté. SYNTH_PER_CLASS par classe.
   C'est la seule façon d'avoir des exemples pour une classe absente (par ex. Q).
"""

from __future__ import annotations

import string
from contextlib import contextmanager
from pathlib import Path

import cv2
import numpy as np

from src.features import CHAR_SIZE, normalize_char

AUG_TARGET = 40        # nombre minimal d'exemples d'entraînement par classe (vrais + augmentés)
SYNTH_PER_CLASS = 20   # caractères synthétiques par classe
CLASSES = list(string.digits + string.ascii_uppercase)

# Polices « type plaque » cherchées dans cet ordre (macOS, Windows, Linux) ; absentes = ignorées.
FONT_CANDIDATES = [
    "/System/Library/Fonts/Supplemental/DIN Condensed Bold.ttf",
    "/System/Library/Fonts/Supplemental/DIN Alternate Bold.ttf",
    "/System/Library/Fonts/Supplemental/Arial Narrow Bold.ttf",
    "/System/Library/Fonts/Supplemental/Arial Narrow.ttf",
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "/System/Library/Fonts/Supplemental/Tahoma Bold.ttf",
    "C:/Windows/Fonts/bahnschrift.ttf",
    "C:/Windows/Fonts/arialnb.ttf",
    "C:/Windows/Fonts/arialn.ttf",
    "C:/Windows/Fonts/arialbd.ttf",
    "C:/Windows/Fonts/tahomabd.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSansCondensed-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSansNarrow-Bold.ttf",
]
HERSHEY = [cv2.FONT_HERSHEY_SIMPLEX, cv2.FONT_HERSHEY_DUPLEX]


@contextmanager
def single_thread_opencv():
    """OpenCV sur un seul thread le temps du bloc, puis réglage précédent rétabli.

    Les fonctions d'OpenCV (rotation, redimensionnement) ne donnent pas exactement les mêmes pixels
    selon le nombre de threads, et ultralytics passe OpenCV à 1 thread quand on l'importe : sans ce
    réglage, les images augmentées dépendaient de l'ordre d'exécution des scripts.
    """
    n = cv2.getNumThreads()
    cv2.setNumThreads(1)
    try:
        yield
    finally:
        cv2.setNumThreads(n)


def available_fonts() -> list[str]:
    return [f for f in FONT_CANDIDATES if Path(f).exists()]


# --------------------------------------------------------------------------- #
# Augmentation
# --------------------------------------------------------------------------- #
def augment_char(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Variante aléatoire plausible d'un caractère normalisé (size x size, uint8)."""
    size = img.shape[0]
    big = cv2.resize(img, (size * 3, size * 3), interpolation=cv2.INTER_LINEAR)
    c = size * 3 / 2
    m = cv2.getRotationMatrix2D((c, c), float(rng.uniform(-7, 7)), float(rng.uniform(0.90, 1.10)))
    m[:, 2] += rng.integers(-3, 4, size=2)  # ±1 px une fois réduit
    big = cv2.warpAffine(big, m, big.shape[::-1], flags=cv2.INTER_LINEAR, borderValue=0)
    op = rng.choice(["none", "dilate", "erode"], p=[0.5, 0.25, 0.25])
    if op != "none":
        k = np.ones((3, 3), np.uint8)
        big = cv2.dilate(big, k) if op == "dilate" else cv2.erode(big, k)
    return cv2.resize(big, (size, size), interpolation=cv2.INTER_AREA)


def augment_to_target(X: np.ndarray, y: np.ndarray, groups: np.ndarray, rng: np.random.Generator,
                      target: int = AUG_TARGET) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Variantes augmentées pour que chaque classe présente atteigne `target` exemples.

    Retourne (X_aug, y_aug, parent_group) : chaque variante garde le groupe (photo) de son
    original, pour rester du même côté que lui en validation croisée.
    """
    out_x, out_y, out_g = [], [], []
    with single_thread_opencv():
        for c in sorted(set(y)):
            idx = np.flatnonzero(y == c)
            for j in range(max(0, target - len(idx))):
                i = idx[j % len(idx)]
                out_x.append(augment_char(X[i], rng)); out_y.append(c); out_g.append(groups[i])
    size = X.shape[1]
    return (np.stack(out_x) if out_x else np.zeros((0, size, size), np.uint8),
            np.array(out_y, dtype=y.dtype), np.array(out_g, dtype=groups.dtype))


# --------------------------------------------------------------------------- #
# Caractères synthétiques
# --------------------------------------------------------------------------- #
def _render_ttf(ch: str, font_path: str, px: int = 96) -> np.ndarray:
    from PIL import Image, ImageDraw, ImageFont
    font = ImageFont.truetype(font_path, px)
    canvas = Image.new("L", (px * 2, px * 2), 0)
    ImageDraw.Draw(canvas).text((px // 2, px // 4), ch, fill=255, font=font)
    return np.array(canvas)


def _render_hershey(ch: str, font: int, thickness: int) -> np.ndarray:
    canvas = np.zeros((160, 160), np.uint8)
    cv2.putText(canvas, ch, (30, 120), font, 3.5, 255, thickness, cv2.LINE_AA)
    return canvas


def synth_chars(rng: np.random.Generator, per_class: int = SYNTH_PER_CLASS, size: int = CHAR_SIZE,
                classes: list[str] = CLASSES) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Caractères dessinés avec des polices, binarisés, normalisés comme les vrais, puis augmentés."""
    fonts = available_fonts()
    # Les polices d'OpenCV ne servent qu'en dernier recours (la « Duplex » barre le zéro : Ø).
    renderers = [("ttf", f) for f in fonts] or [("hershey", h) for h in HERSHEY]
    X, y = [], []
    with single_thread_opencv():
        for c in classes:
            for j in range(per_class):
                kind, f = renderers[j % len(renderers)]
                img = _render_ttf(c, f) if kind == "ttf" else _render_hershey(c, f, int(rng.integers(6, 11)))
                _, mask = cv2.threshold(img, 127, 255, cv2.THRESH_BINARY)
                X.append(augment_char(normalize_char(mask, size), rng)); y.append(c)
    used = [Path(f).stem for f in fonts] or ["OpenCV Hershey Simplex", "OpenCV Hershey Duplex"]
    return np.stack(X), np.array(y), used


# --------------------------------------------------------------------------- #
# Figure explicative
# --------------------------------------------------------------------------- #
def figure(dataset: Path, out: Path, labels: tuple[str, ...] = ("7", "K", "W"), n_aug: int = 6,
           synth_labels: str = "0O8BQZ2S5") -> Path:
    """Ligne par caractère : un vrai exemple puis n_aug variantes ; dernière ligne : synthétiques."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    d = np.load(dataset)
    X, y, split = d["X"], d["y"], d["split"]
    rng = np.random.default_rng(0)
    rows = len(labels) + 1
    cols = max(n_aug + 1, len(synth_labels))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 0.95, rows * 1.15))
    for ax in axes.ravel():
        ax.axis("off")
    for r, c in enumerate(labels):
        i = int(np.flatnonzero((y == c) & (split == "train"))[0])
        axes[r, 0].imshow(X[i], cmap="gray")
        axes[r, 0].set_title(f"vrai « {c} »", fontsize=8)
        for k in range(n_aug):
            axes[r, k + 1].imshow(augment_char(X[i], rng), cmap="gray")
            axes[r, k + 1].set_title("augmenté", fontsize=7, color="#555")
    xs, ys, fonts = synth_chars(rng, 1, X.shape[1], list(synth_labels))
    for k, (img, c) in enumerate(zip(xs, ys)):
        axes[-1, k].imshow(img, cmap="gray")
        axes[-1, k].set_title(f"synth. « {c} »", fontsize=7, color="#555")
    fig.suptitle("Augmentation (rotation, échelle, décalage, épaisseur) et caractères synthétiques", fontsize=9)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=110)
    plt.close(fig)
    return out


if __name__ == "__main__":
    import argparse
    from src.paths import CHARS_DIR, ROOT
    p = argparse.ArgumentParser(description="Figure d'exemples d'augmentation et de caractères synthétiques.")
    p.add_argument("--dataset", type=Path, default=CHARS_DIR / "dataset_provisional.npz")
    p.add_argument("--out", type=Path, default=ROOT / "docs" / "images" / "augmentation_example.png")
    a = p.parse_args()
    print(figure(a.dataset, a.out))
