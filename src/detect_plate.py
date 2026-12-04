"""Phase 2a — Inférence du détecteur : image -> boîte(s) de plaque -> plaque recadrée en pleine résolution.

Principe :
    1. YOLOv8n prédit les boîtes sur l'image prétraitée 320x320 ;
    2. les boîtes sont ramenées dans le repère de l'image ORIGINALE grâce aux paramètres
       du letterbox (échelle + bandes grises) : ceux de data/yolo/meta.json pour les
       images du dataset, ou ceux calculés à la volée pour une nouvelle image ;
    3. chaque boîte est élargie d'une petite marge (pour ne pas couper un caractère au bord),
       puis la plaque est recadrée dans l'image originale (pleine résolution, plus lisible
       que la version 320x320 pour segmenter les caractères).

Sorties (mode dataset) :
    data/plates/<split>/<image>_<k>.png   plaques recadrées (k = rang par confiance décroissante)
    data/plates/detections_<split>.json   boîtes (repère original), confiances, IoU avec la vérité
    outputs/detect_plate_examples.png     quelques images avec boîte + plaque recadrée

Usage :
    python -m src.detect_plate --split val            # toutes les images du split val
    python -m src.detect_plate --split all            # train + val (utile pour annoter les caractères)
    python -m src.detect_plate --image chemin/vers/voiture.png
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from tqdm import tqdm  # noqa: E402

from src.convert_voc_to_yolo import CLASSES, clean_boxes, parse_voc_xml  # noqa: E402
from src.paths import DATA_DIR, IMG_SIZE, MODELS_DIR, OUTPUTS_DIR, RAW_ANNOTATIONS_DIR, RAW_IMAGES_DIR, YOLO_DIR  # noqa: E402
from src.preprocessing import ResizeMeta, inverse_transform_boxes, load_image, preprocess_image  # noqa: E402

PLATES_DIR = DATA_DIR / "plates"
DEFAULT_WEIGHTS = MODELS_DIR / "yolov8n_plate.pt"
DEFAULT_CONF = 0.25
DEFAULT_MARGIN = 0.25  # marge de chaque côté = 25 % de la hauteur de la plaque (voir docs/explications.md)


@dataclass
class PlateDetection:
    box: tuple[int, int, int, int]  # xmin, ymin, xmax, ymax dans l'image originale, marge incluse
    raw_box: tuple[float, float, float, float]  # boîte prédite ramenée dans l'original, sans marge
    box_320: tuple[float, float, float, float]  # boîte prédite dans l'image 320x320
    confidence: float
    crop: np.ndarray  # plaque recadrée (BGR, pleine résolution)


# --------------------------------------------------------------------------- #
# Chargement
# --------------------------------------------------------------------------- #
def load_detector(weights: Path = DEFAULT_WEIGHTS):
    """Charge le modèle YOLO entraîné (models/yolov8n_plate.pt)."""
    from ultralytics import YOLO

    if not Path(weights).exists():
        raise FileNotFoundError(f"{weights} introuvable : lancez d'abord python -m src.train_detector")
    return YOLO(str(weights))


def load_dataset_meta(yolo_dir: Path = YOLO_DIR) -> dict:
    """Lit data/yolo/meta.json (config de prétraitement + paramètres de redimensionnement par image)."""
    path = yolo_dir / "meta.json"
    if not path.exists():
        raise FileNotFoundError(f"{path} introuvable : lancez d'abord python -m src.convert_voc_to_yolo")
    return json.loads(path.read_text())


# --------------------------------------------------------------------------- #
# Géométrie
# --------------------------------------------------------------------------- #
def expand_box(box: np.ndarray, margin: float, img_w: int, img_h: int) -> tuple[int, int, int, int]:
    """Élargit une boîte de `margin` x sa hauteur de chaque côté, puis la borne à l'image (entiers).

    Exemple : plaque de 193x48 px, margin=0.25 -> 12 px ajoutés de chaque côté -> 217x72 px.
    """
    x0, y0, x1, y1 = map(float, box)
    m = margin * (y1 - y0)
    return (
        int(max(0, np.floor(x0 - m))),
        int(max(0, np.floor(y0 - m))),
        int(min(img_w, np.ceil(x1 + m))),
        int(min(img_h, np.ceil(y1 + m))),
    )


# --------------------------------------------------------------------------- #
# Détection
# --------------------------------------------------------------------------- #
def detect_on_preprocessed(
    model,
    image_320: np.ndarray,
    meta: ResizeMeta,
    original: np.ndarray,
    conf: float = DEFAULT_CONF,
    margin: float = DEFAULT_MARGIN,
    max_det: int = 10,
) -> list[PlateDetection]:
    """Détecte sur l'image 320x320 déjà prétraitée et recadre dans l'image `original`.

    Les détections sont triées par confiance décroissante.
    """
    res = model.predict(image_320, imgsz=IMG_SIZE, conf=conf, max_det=max_det, device="cpu", verbose=False)[0]
    boxes_320 = res.boxes.xyxy.cpu().numpy()
    confs = res.boxes.conf.cpu().numpy()
    order = np.argsort(-confs)
    boxes_320, confs = boxes_320[order], confs[order]

    boxes_orig = inverse_transform_boxes(boxes_320, meta)  # 320x320 -> repère de l'image originale
    h, w = original.shape[:2]
    if (w, h) != (meta.orig_w, meta.orig_h):
        raise ValueError(f"L'image originale fait {w}x{h} mais meta attend {meta.orig_w}x{meta.orig_h}")

    out = []
    for b320, bo, c in zip(boxes_320, boxes_orig, confs):
        x0, y0, x1, y1 = expand_box(bo, margin, w, h)
        if x1 - x0 < 2 or y1 - y0 < 2:
            continue
        out.append(PlateDetection(
            box=(x0, y0, x1, y1),
            raw_box=tuple(float(v) for v in bo),
            box_320=tuple(float(v) for v in b320),
            confidence=float(c),
            crop=original[y0:y1, x0:x1].copy(),
        ))
    return out


def detect_plates(
    model, image: np.ndarray, conf: float = DEFAULT_CONF, margin: float = DEFAULT_MARGIN,
    preprocess_cfg: dict | None = None,
) -> list[PlateDetection]:
    """Détection sur une NOUVELLE image BGR (hors dataset) : prétraitement à la volée puis détection.

    `preprocess_cfg` reprend la config utilisée pour créer le dataset (taille, mode, noyau),
    pour que l'inférence voie exactement le même type d'image qu'à l'entraînement.
    """
    cfg = preprocess_cfg or {}
    img_320, meta = preprocess_image(
        image,
        size=cfg.get("size", IMG_SIZE),
        resize_mode=cfg.get("resize_mode", "letterbox"),
        morph_kernel=cfg.get("morph_kernel", 1),
    )
    return detect_on_preprocessed(model, img_320, meta, image, conf, margin)


def detect_dataset_image(model, stem: str, meta_all: dict, conf: float = DEFAULT_CONF,
                         margin: float = DEFAULT_MARGIN) -> tuple[np.ndarray, list[PlateDetection]]:
    """Détection sur une image du dataset : image 320x320 de data/yolo + paramètres de meta.json."""
    info = meta_all["images"][stem]
    img_320 = cv2.imread(str(YOLO_DIR / "images" / info["split"] / f"{stem}.png"))
    original = load_image(RAW_IMAGES_DIR / info["source_image"])
    return original, detect_on_preprocessed(model, img_320, ResizeMeta(**info["resize"]), original, conf, margin)


# --------------------------------------------------------------------------- #
# Évaluation du recadrage + sauvegardes
# --------------------------------------------------------------------------- #
def _iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def _gt_boxes_original(stem: str, w: int, h: int) -> np.ndarray:
    ann = parse_voc_xml(RAW_ANNOTATIONS_DIR / f"{stem}.xml")
    b = [o.box for o in ann.objects if o.name in CLASSES]
    return clean_boxes(np.array(b).reshape(-1, 4), w, h)[0]


def _contains(outer, inner) -> bool:
    return outer[0] <= inner[0] and outer[1] <= inner[1] and outer[2] >= inner[2] and outer[3] >= inner[3]


def run_on_split(model, split: str, conf: float, margin: float, n_examples: int = 6) -> dict:
    meta_all = load_dataset_meta()
    stems = sorted(s for s, i in meta_all["images"].items() if split == "all" or i["split"] == split)
    out_dir = PLATES_DIR / split
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("*.png"):  # fichiers générés par ce script uniquement
        old.unlink()

    records, examples = [], []
    for stem in tqdm(stems, desc=f"détection {split}"):
        original, dets = detect_dataset_image(model, stem, meta_all, conf, margin)
        h, w = original.shape[:2]
        gt = _gt_boxes_original(stem, w, h)
        rec = {"image": stem, "split": meta_all["images"][stem]["split"], "n_gt": len(gt), "detections": []}
        for k, d in enumerate(dets):
            name = f"{stem}_{k}.png"
            cv2.imwrite(str(out_dir / name), d.crop)
            best = max((_iou(d.raw_box, g) for g in gt), default=0.0)
            covers = any(_contains(d.box, g) for g in gt)
            rec["detections"].append({
                "crop": name, "confidence": round(d.confidence, 4),
                "box_original_with_margin": list(d.box),
                "box_original": [round(v, 1) for v in d.raw_box],
                "box_320": [round(v, 1) for v in d.box_320],
                "iou_with_gt": round(best, 3), "crop_contains_whole_gt_plate": covers,
            })
        records.append(rec)
        if dets and len(examples) < n_examples:
            examples.append((stem, original, dets, gt))

    ious = [r["detections"][0]["iou_with_gt"] for r in records if r["detections"]]
    contains = [r["detections"][0]["crop_contains_whole_gt_plate"] for r in records if r["detections"]]
    summary = {
        "split": split, "images": len(records),
        "images_with_detection": sum(bool(r["detections"]) for r in records),
        "crops_saved": sum(len(r["detections"]) for r in records),
        "top1_mean_iou_original_frame": round(float(np.mean(ious)), 3) if ious else None,
        "top1_crop_contains_whole_plate_pct": round(100 * float(np.mean(contains)), 1) if contains else None,
        "conf": conf, "margin": margin,
    }
    (PLATES_DIR / f"detections_{split}.json").write_text(json.dumps({"summary": summary, "images": records}, indent=1))
    _save_examples(examples)
    print("[ok] " + json.dumps(summary, ensure_ascii=False))
    print(f"[ok] plaques recadrées -> {out_dir}")
    return summary


def _save_examples(examples: list, out_path: Path = OUTPUTS_DIR / "detect_plate_examples.png") -> None:
    if not examples:
        return
    fig, axes = plt.subplots(len(examples), 2, figsize=(11, 3.4 * len(examples)),
                             gridspec_kw={"width_ratios": [2, 1]})
    axes = np.atleast_2d(axes)
    for (stem, orig, dets, gt), row in zip(examples, axes):
        vis = orig.copy()
        t = max(2, orig.shape[1] // 250)
        for g in gt.round().astype(int):
            cv2.rectangle(vis, tuple(g[:2]), tuple(g[2:]), (0, 200, 0), t)  # vert = vérité
        d = dets[0]
        cv2.rectangle(vis, d.box[:2], d.box[2:], (0, 0, 255), t)  # rouge = recadrage (avec marge)
        row[0].imshow(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB))
        row[0].set_title(f"{stem} — original {orig.shape[1]}x{orig.shape[0]} (vert = vérité, rouge = recadrage)", fontsize=8)
        row[1].imshow(cv2.cvtColor(d.crop, cv2.COLOR_BGR2RGB))
        row[1].set_title(f"plaque recadrée {d.crop.shape[1]}x{d.crop.shape[0]} px — conf {d.confidence:.2f}", fontsize=8)
        for ax in row:
            ax.axis("off")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=110)
    plt.close(fig)
    print(f"[ok] exemples -> {out_path}")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--split", choices=["train", "val", "all"])
    g.add_argument("--image", type=Path)
    p.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    p.add_argument("--conf", type=float, default=DEFAULT_CONF)
    p.add_argument("--margin", type=float, default=DEFAULT_MARGIN)
    p.add_argument("--out", type=Path, default=OUTPUTS_DIR / "single", help="Dossier de sortie pour --image.")
    a = p.parse_args(argv)

    model = load_detector(a.weights)
    if a.split:
        run_on_split(model, a.split, a.conf, a.margin)
        return 0

    cfg = load_dataset_meta()["config"] if (YOLO_DIR / "meta.json").exists() else None
    dets = detect_plates(model, load_image(a.image), a.conf, a.margin, cfg)
    a.out.mkdir(parents=True, exist_ok=True)
    for k, d in enumerate(dets):
        path = a.out / f"{a.image.stem}_{k}.png"
        cv2.imwrite(str(path), d.crop)
        print(f"plaque {k} : box={d.box} conf={d.confidence:.2f} -> {path}")
    if not dets:
        print("Aucune plaque détectée.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
