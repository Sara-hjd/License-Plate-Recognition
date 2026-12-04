"""Chemins centraux du projet (évite de dupliquer des chemins en dur dans chaque script)."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
RAW_IMAGES_DIR = RAW_DIR / "images"
RAW_ANNOTATIONS_DIR = RAW_DIR / "annotations"
YOLO_DIR = DATA_DIR / "yolo"
CHARS_DIR = DATA_DIR / "chars"

MODELS_DIR = ROOT / "models"
OUTPUTS_DIR = ROOT / "outputs"

KAGGLE_DATASET = "andrewmvd/car-plate-detection"
IMG_SIZE = 320
