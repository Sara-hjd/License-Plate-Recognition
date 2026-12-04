"""Phase 2b — Segmentation des caractères d'une plaque recadrée, par contours OpenCV.

Étapes :
    1. niveaux de gris (+ éventuel agrandissement de la plaque, par ex. hauteur fixe de 100 px) ;
    2. binarisation Otsu ou adaptative, en inversant si besoin pour obtenir des caractères
       blancs sur fond noir ;
    3. ouverture/fermeture légère (src.preprocessing.open_close) pour nettoyer ;
    4. cv2.findContours (RETR_EXTERNAL) -> boîtes englobantes ;
    5. filtrage : ratio hauteur/largeur, aire relative, hauteur relative à la plaque ;
    6. tri de gauche à droite (x croissant) ;
    7. extraction de chaque caractère (avec une petite marge) en image binaire.

Sortie utilisée par src.features et src.recognize.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class CharFilterParams:
    """Seuils de filtrage des contours (à régler sur le dataset)."""

    min_aspect: float = 1.0  # hauteur / largeur minimale
    max_aspect: float = 6.0  # hauteur / largeur maximale (le « 1 » ou le « I » sont très fins)
    min_height_ratio: float = 0.3  # hauteur du caractère / hauteur de la plaque
    max_height_ratio: float = 0.95
    min_area_ratio: float = 0.005  # aire du caractère / aire de la plaque
    max_area_ratio: float = 0.15


def binarize(plate_bgr: np.ndarray, method: str = "otsu") -> np.ndarray:
    """Plaque BGR -> image binaire (caractères blancs = 255, fond = 0).

    TODO : gris, flou léger, cv2.threshold(..., THRESH_BINARY_INV + THRESH_OTSU) ou
           cv2.adaptiveThreshold ; inverser si le fond est majoritairement blanc.
    """
    raise NotImplementedError


def find_char_boxes(binary: np.ndarray, params: CharFilterParams = CharFilterParams()) -> list[tuple[int, int, int, int]]:
    """Contours -> boîtes (x, y, w, h) filtrées et triées de gauche à droite.

    TODO : findContours, boundingRect, filtres de `params`, tri sur x.
    """
    raise NotImplementedError


def segment_characters(plate_bgr: np.ndarray, method: str = "otsu", params: CharFilterParams = CharFilterParams()) -> list[np.ndarray]:
    """Pipeline complet : plaque recadrée -> liste d'images binaires de caractères (ordre de lecture).

    TODO : binarize -> open_close -> find_char_boxes -> recadrage avec marge.
    """
    raise NotImplementedError


if __name__ == "__main__":
    # TODO : CLI pour visualiser la segmentation d'une plaque (boîtes dessinées) dans outputs/
    raise SystemExit("TODO: segment_chars non implémenté")
