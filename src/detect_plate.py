"""Phase 2a — Inférence du détecteur : image -> boîte(s) de plaque + recadrage.

Principe :
    1. prétraiter l'image exactement comme à l'entraînement (src.preprocessing.preprocess_image) ;
    2. prédire avec YOLOv8n à 320x320 ;
    3. ramener les boîtes dans le repère de l'image originale (inverse_transform_boxes) ;
    4. recadrer la plaque dans l'image originale (pleine résolution, plus lisible pour l'OCR).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from src.paths import MODELS_DIR


@dataclass
class PlateDetection:
    box: tuple[int, int, int, int]  # xmin, ymin, xmax, ymax dans l'image originale
    confidence: float
    crop: np.ndarray  # plaque recadrée (BGR)


def load_detector(weights: Path = MODELS_DIR / "yolov8n_plate.pt"):
    """Charge le modèle YOLO entraîné.

    TODO : return ultralytics.YOLO(str(weights))
    """
    raise NotImplementedError


def detect_plates(model, image: np.ndarray, conf: float = 0.25, margin: float = 0.05) -> list[PlateDetection]:
    """Détecte les plaques d'une image BGR originale, triées par confiance décroissante.

    TODO :
        - proc, meta = preprocess_image(image)
        - res = model.predict(proc, imgsz=320, conf=conf, device="cpu", verbose=False)[0]
        - boxes = inverse_transform_boxes(res.boxes.xyxy.numpy(), meta)
        - élargir chaque boîte de `margin` (pour ne pas couper les caractères en bordure),
          la borner à l'image puis recadrer.
    """
    raise NotImplementedError


if __name__ == "__main__":
    # TODO : CLI --image path --out outputs/... pour dessiner la détection
    raise SystemExit("TODO: detect_plate non implémenté")
