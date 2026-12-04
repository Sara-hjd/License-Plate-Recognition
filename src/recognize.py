"""Phase 4 — Inférence complète : image -> chaîne alphanumérique de la plaque.

    image ─► preprocess (320x320, ouverture/fermeture) ─► YOLOv8n ─► plaque recadrée
          ─► segmentation des caractères ─► features (raw | HOG) ─► K-NN | SVM ─► "AB123CD"

Usage prévu :
    python -m src.recognize --image data/raw/images/Cars10.png --clf svm --features hog
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class RecognitionResult:
    text: str
    plate_box: tuple[int, int, int, int] | None
    plate_confidence: float
    char_boxes: list[tuple[int, int, int, int]]


def load_models(detector_weights: Path, classifier_path: Path):
    """Charge le détecteur YOLO et le classifieur joblib.

    TODO
    """
    raise NotImplementedError


def recognize_plate(image: np.ndarray, detector, classifier, feature_kind: str = "hog") -> RecognitionResult:
    """Pipeline complet sur une image BGR.

    TODO : detect_plates -> segment_characters -> extract_features -> classifier.predict -> "".join
    """
    raise NotImplementedError


def draw_result(image: np.ndarray, result: RecognitionResult) -> np.ndarray:
    """Dessine la boîte de la plaque et le texte reconnu.

    TODO
    """
    raise NotImplementedError


if __name__ == "__main__":
    raise SystemExit("TODO: recognize non implémenté")
