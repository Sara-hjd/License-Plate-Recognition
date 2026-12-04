"""Phase 3a — Extraction de caractéristiques des caractères segmentés.

Deux familles de features à comparer :
    - pixels bruts : caractère redimensionné en 20x20 (ou 28x28), normalisé dans [0, 1],
      puis aplati (400 ou 784 dimensions) ;
    - HOG (skimage.feature.hog) sur le même caractère redimensionné.
"""

from __future__ import annotations

import numpy as np

CHAR_SIZE = 20  # ou 28


def normalize_char(char_img: np.ndarray, size: int = CHAR_SIZE) -> np.ndarray:
    """Centre le caractère dans un carré (padding, ratio conservé) puis le redimensionne en size x size, float32 dans [0, 1].

    TODO : padding pour rendre carré, cv2.resize(INTER_AREA), division par 255.
    """
    raise NotImplementedError


def raw_pixel_features(char_img: np.ndarray, size: int = CHAR_SIZE) -> np.ndarray:
    """Vecteur de pixels bruts (size*size,).

    TODO : normalize_char(...).ravel()
    """
    raise NotImplementedError


def hog_features(
    char_img: np.ndarray,
    size: int = CHAR_SIZE,
    orientations: int = 9,
    pixels_per_cell: tuple[int, int] = (5, 5),
    cells_per_block: tuple[int, int] = (2, 2),
) -> np.ndarray:
    """Descripteur HOG du caractère normalisé.

    TODO : skimage.feature.hog(normalize_char(...), orientations=..., pixels_per_cell=...,
           cells_per_block=..., block_norm="L2-Hys")
    """
    raise NotImplementedError


def extract_features(chars: list[np.ndarray], kind: str = "hog", size: int = CHAR_SIZE) -> np.ndarray:
    """Matrice de features (n_chars, d) pour kind in {"raw", "hog"}.

    TODO : empiler raw_pixel_features ou hog_features.
    """
    raise NotImplementedError
