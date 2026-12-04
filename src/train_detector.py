"""Phase 2a — Entraînement du détecteur de plaques YOLOv8-nano (CPU, imgsz=320).

Entrée  : data/yolo/data.yaml (généré par src.convert_voc_to_yolo)
Sortie  : models/yolov8n_plate.pt (meilleurs poids) + courbes dans runs/

Usage prévu :
    python -m src.train_detector --epochs 50 --batch 16
"""

from __future__ import annotations

from pathlib import Path

from src.paths import IMG_SIZE, MODELS_DIR, YOLO_DIR


def train(
    data_yaml: Path = YOLO_DIR / "data.yaml",
    epochs: int = 50,
    batch: int = 16,
    imgsz: int = IMG_SIZE,
    weights: str = "yolov8n.pt",
    seed: int = 42,
) -> Path:
    """Fine-tune YOLOv8n sur le dataset de plaques, sur CPU.

    TODO :
        - YOLO(weights).train(data=..., imgsz=imgsz, epochs=..., batch=..., device="cpu",
          workers=..., seed=seed, project="runs/detect", name="plate")
        - les images étant déjà en 320x320, garder imgsz=320 ;
        - copier runs/.../weights/best.pt vers models/yolov8n_plate.pt ;
        - retourner le chemin des poids.
    """
    raise NotImplementedError


def evaluate(weights: Path = MODELS_DIR / "yolov8n_plate.pt", data_yaml: Path = YOLO_DIR / "data.yaml") -> dict:
    """Évalue le détecteur sur le split val (mAP50, mAP50-95, précision, rappel).

    TODO : YOLO(weights).val(data=..., imgsz=320, device="cpu") et retourner les métriques.
    """
    raise NotImplementedError


if __name__ == "__main__":
    # TODO : argparse (epochs, batch, weights...) puis train() et evaluate()
    raise SystemExit("TODO: train_detector non implémenté")
