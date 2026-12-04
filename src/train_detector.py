"""Phase 2a — Entraînement et évaluation du détecteur de plaques YOLOv8-nano (CPU, imgsz=320).

Entrée  : data/yolo/data.yaml (généré par src.convert_voc_to_yolo)
Sorties :
    models/yolov8n_plate.pt            meilleurs poids (copie de runs/detect/plate/weights/best.pt)
    runs/detect/plate/                 courbes d'entraînement (results.png, results.csv, ...)
    runs/detect/plate_val/             courbes d'évaluation (PR_curve.png, confusion_matrix.png, ...)
    outputs/detector_val_metrics.json  précision, rappel, mAP50, mAP50-95 sur le split val
    outputs/detector_val_success.png   exemples de détections réussies
    outputs/detector_val_failures.png  exemples de détections ratées (ou les moins bonnes)

Usage :
    python -m src.train_detector                     # entraînement + évaluation + galeries
    python -m src.train_detector --epochs 2          # essai rapide
    python -m src.train_detector --eval-only         # réévalue models/yolov8n_plate.pt
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from src.convert_voc_to_yolo import read_yolo_label, yolo_to_boxes  # noqa: E402
from src.paths import IMG_SIZE, MODELS_DIR, OUTPUTS_DIR, ROOT, YOLO_DIR  # noqa: E402

RUNS_DIR = ROOT / "runs" / "detect"
DETECTOR_WEIGHTS = MODELS_DIR / "yolov8n_plate.pt"
PRETRAINED = MODELS_DIR / "yolov8n.pt"  # poids pré-entraînés sur COCO, téléchargés automatiquement


def train(
    data_yaml: Path = YOLO_DIR / "data.yaml",
    epochs: int = 100,
    patience: int = 20,
    batch: int = 16,
    imgsz: int = IMG_SIZE,
    workers: int = 4,
    seed: int = 42,
    name: str = "plate",
) -> Path:
    """Fine-tune YOLOv8n (pré-entraîné sur COCO) sur le dataset de plaques, sur CPU.

    - `epochs` : nombre maximal de passages sur les 346 images d'entraînement ;
    - `patience` : arrêt anticipé si le score de validation (fitness = 0.1·mAP50 + 0.9·mAP50-95)
      ne s'améliore plus pendant `patience` epochs.
    """
    from ultralytics import YOLO

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(PRETRAINED))  # téléchargé dans models/ au premier appel
    t0 = time.time()
    model.train(
        data=str(data_yaml),
        imgsz=imgsz,
        epochs=epochs,
        patience=patience,
        batch=batch,
        device="cpu",
        workers=workers,
        seed=seed,
        deterministic=True,
        cache="ram",  # 346 images 320x320 : quelques dizaines de Mo, accélère chaque epoch
        project=str(RUNS_DIR),
        name=name,
        exist_ok=True,
        plots=True,
        verbose=False,
    )
    minutes = (time.time() - t0) / 60
    best = Path(model.trainer.best)
    shutil.copy2(best, DETECTOR_WEIGHTS)
    print(f"[ok] entraînement terminé en {minutes:.1f} min — meilleurs poids : {DETECTOR_WEIGHTS}")
    return DETECTOR_WEIGHTS


def evaluate(weights: Path = DETECTOR_WEIGHTS, data_yaml: Path = YOLO_DIR / "data.yaml") -> dict:
    """Évalue le détecteur sur le split val et sauvegarde les métriques dans outputs/."""
    from ultralytics import YOLO

    m = YOLO(str(weights)).val(
        data=str(data_yaml), imgsz=IMG_SIZE, split="val", device="cpu", batch=16,
        project=str(RUNS_DIR), name="plate_val", exist_ok=True, plots=True, verbose=False,
    )
    metrics = {
        "precision": float(m.box.mp),
        "recall": float(m.box.mr),
        "mAP50": float(m.box.map50),
        "mAP50-95": float(m.box.map),
    }
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    (OUTPUTS_DIR / "detector_val_metrics.json").write_text(json.dumps(metrics, indent=2))
    print("[val] " + "  ".join(f"{k}={v:.3f}" for k, v in metrics.items()))
    return metrics


# --------------------------------------------------------------------------- #
# Galeries de réussites / échecs
# --------------------------------------------------------------------------- #
def box_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU entre deux ensembles de boîtes (N,4) et (M,4) [xmin,ymin,xmax,ymax] -> matrice (N,M)."""
    a, b = np.asarray(a, float).reshape(-1, 4), np.asarray(b, float).reshape(-1, 4)
    ix0 = np.maximum(a[:, None, 0], b[None, :, 0])
    iy0 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix1 = np.minimum(a[:, None, 2], b[None, :, 2])
    iy1 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = (ix1 - ix0).clip(0) * (iy1 - iy0).clip(0)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-9)


def score_val_images(weights: Path = DETECTOR_WEIGHTS, conf: float = 0.25, iou_ok: float = 0.5) -> list[dict]:
    """Pour chaque image val : vérité terrain, prédictions, IoU, et statut réussite/échec.

    Une image est « réussie » si chaque plaque réelle est trouvée avec IoU >= `iou_ok` et
    qu'il n'y a aucune détection en trop (faux positif).
    """
    from ultralytics import YOLO

    model = YOLO(str(weights))
    out = []
    for img_path in sorted((YOLO_DIR / "images" / "val").glob("*.png")):
        img = cv2.imread(str(img_path))
        h, w = img.shape[:2]
        _, gt_norm = read_yolo_label(YOLO_DIR / "labels" / "val" / f"{img_path.stem}.txt")
        gt = yolo_to_boxes(gt_norm, w, h)
        r = model.predict(img, imgsz=IMG_SIZE, conf=conf, device="cpu", verbose=False)[0]
        pred = r.boxes.xyxy.cpu().numpy()
        confs = r.boxes.conf.cpu().numpy()
        iou = box_iou(gt, pred) if len(gt) and len(pred) else np.zeros((len(gt), len(pred)))
        best_iou_gt = iou.max(axis=1) if iou.size else np.zeros(len(gt))
        best_iou_pred = iou.max(axis=0) if iou.size else np.zeros(len(pred))
        n_missed = int((best_iou_gt < iou_ok).sum())
        n_fp = int((best_iou_pred < iou_ok).sum())
        out.append({
            "stem": img_path.stem, "image": img, "gt": gt, "pred": pred, "conf": confs,
            "min_iou": float(best_iou_gt.min()) if len(gt) else 1.0,
            "missed": n_missed, "false_pos": n_fp, "ok": n_missed == 0 and n_fp == 0,
        })
    return out


def _draw_panel(ax, rec: dict) -> None:
    vis = rec["image"].copy()
    for x0, y0, x1, y1 in rec["gt"].round().astype(int):
        cv2.rectangle(vis, (x0, y0), (x1, y1), (0, 200, 0), 2)  # vert = vérité terrain
    for (x0, y0, x1, y1), c in zip(rec["pred"].round().astype(int), rec["conf"]):
        cv2.rectangle(vis, (x0, y0), (x1, y1), (0, 0, 255), 1)  # rouge = prédiction
        cv2.putText(vis, f"{c:.2f}", (x0, max(10, y0 - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 0, 255), 1)
    ax.imshow(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB))
    status = "OK" if rec["ok"] else f"ratée : {rec['missed']} manquée(s), {rec['false_pos']} en trop"
    ax.set_title(f"{rec['stem']} — IoU min {rec['min_iou']:.2f}\n{status}", fontsize=8)
    ax.axis("off")


def make_galleries(records: list[dict], n: int = 6) -> dict:
    """Sauve une galerie de réussites (meilleures IoU) et une d'échecs (complétée par les cas limites)."""
    ok = sorted([r for r in records if r["ok"]], key=lambda r: -r["min_iou"])
    ko = sorted([r for r in records if not r["ok"]], key=lambda r: r["min_iou"])
    # S'il y a moins de n échecs, on complète avec les réussites les moins bonnes (cas limites).
    hard = (ko + sorted(ok, key=lambda r: r["min_iou"]))[:n]
    paths = {}
    for name, recs, title in [
        ("success", ok[:n], "Détections réussies (vert = vérité, rouge = prédiction + confiance)"),
        ("failures", hard, f"Détections ratées ({len(ko)} image(s) en échec), puis cas les plus difficiles"),
    ]:
        if not recs:
            continue
        cols = 3
        rows = int(np.ceil(len(recs) / cols))
        fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 4.3 * rows))
        for ax in np.ravel(axes):
            ax.axis("off")
        for ax, rec in zip(np.ravel(axes), recs):
            _draw_panel(ax, rec)
        fig.suptitle(title, fontsize=10)
        fig.tight_layout()
        paths[name] = OUTPUTS_DIR / f"detector_val_{name}.png"
        fig.savefig(paths[name], dpi=110)
        plt.close(fig)
    summary = {
        "val_images": len(records),
        "images_ok": len(ok),
        "images_failed": len(ko),
        "failed": [{"stem": r["stem"], "missed": r["missed"], "false_pos": r["false_pos"],
                    "min_iou": round(r["min_iou"], 3)} for r in ko],
    }
    (OUTPUTS_DIR / "detector_val_per_image.json").write_text(json.dumps(summary, indent=2))
    print(f"[gal] {len(ok)}/{len(records)} images val réussies, {len(ko)} en échec -> {[str(p) for p in paths.values()]}")
    return summary


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--patience", type=int, default=20)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--name", default="plate")
    p.add_argument("--eval-only", action="store_true", help="Ne pas entraîner, évaluer models/yolov8n_plate.pt.")
    a = p.parse_args(argv)

    if not a.eval_only:
        train(epochs=a.epochs, patience=a.patience, batch=a.batch, workers=a.workers, name=a.name)
    evaluate()
    make_galleries(score_val_images())
    return 0


if __name__ == "__main__":
    sys.exit(main())
