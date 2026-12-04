"""Vérification de la conversion VOC -> YOLO.

1. Contrôle visuel : pour N images, on affiche côte à côte
     - à gauche, l'image originale avec la boîte du XML Pascal VOC (vert) ;
     - à droite, l'image prétraitée 320x320 avec la boîte relue depuis le .txt YOLO (rouge).
   La figure est enregistrée dans outputs/.
3. Contrôle de fuite : aucun groupe de copies (src.duplicates) ne doit être à la fois en train et en val.
2. Contrôle numérique sur tout le dataset : chaque label YOLO est ramené dans le repère
   de l'image originale (inverse du letterbox), puis comparé à la boîte du XML.
   L'écart maximal doit rester de l'ordre du pixel (arrondi du redimensionnement).

Usage :
    python -m src.check_yolo_labels --n 3 --seed 0
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from src.convert_voc_to_yolo import CLASSES, clean_boxes, parse_voc_xml, read_yolo_label, yolo_to_boxes  # noqa: E402
from src.paths import OUTPUTS_DIR, RAW_ANNOTATIONS_DIR, RAW_IMAGES_DIR, YOLO_DIR  # noqa: E402
from src.preprocessing import ResizeMeta, inverse_transform_boxes, load_image  # noqa: E402


def _voc_boxes_in_image_frame(stem: str, img_w: int, img_h: int) -> np.ndarray:
    ann = parse_voc_xml(RAW_ANNOTATIONS_DIR / f"{stem}.xml")
    sx = img_w / ann.width if ann.width else 1.0
    sy = img_h / ann.height if ann.height else 1.0
    b = [[o.box[0] * sx, o.box[1] * sy, o.box[2] * sx, o.box[3] * sy] for o in ann.objects if o.name in CLASSES]
    return clean_boxes(np.array(b).reshape(-1, 4), img_w, img_h)[0]


def numeric_check(meta: dict, yolo_dir: Path) -> dict:
    """Aller-retour YOLO -> repère original, comparé au XML, sur toutes les images."""
    errors, count_mismatch = [], []
    for stem, info in meta["images"].items():
        rm = ResizeMeta(**info["resize"])
        _, yolo = read_yolo_label(yolo_dir / "labels" / info["split"] / f"{stem}.txt")
        back = inverse_transform_boxes(yolo_to_boxes(yolo, rm.new_w, rm.new_h), rm)
        ref = _voc_boxes_in_image_frame(stem, rm.orig_w, rm.orig_h)
        if len(back) != len(ref):
            count_mismatch.append(stem)
            continue
        if len(ref):
            errors.append(np.abs(back - ref).max())
    errs = np.array(errors) if errors else np.zeros(1)
    return {
        "images_checked": len(meta["images"]),
        "box_count_mismatch": count_mismatch,
        "max_abs_error_px": float(errs.max()),
        "mean_max_error_px": float(errs.mean()),
    }


def leakage_check(meta: dict) -> list[str]:
    """Groupes de copies présents à la fois dans train et dans val (doit être vide)."""
    splits_of: dict[str, set] = {}
    for info in meta["images"].values():
        splits_of.setdefault(info.get("group"), set()).add(info["split"])
    return sorted(g for g, sp in splits_of.items() if g is not None and len(sp) > 1)


def visual_check(meta: dict, yolo_dir: Path, n: int, seed: int, out_path: Path) -> Path:
    stems = sorted(meta["images"])
    # Une image de chaque split en priorité, puis complétée au hasard (graine fixe).
    rng = random.Random(seed)
    by_split = {s: [k for k in stems if meta["images"][k]["split"] == s] for s in ("train", "val")}
    picks = [rng.choice(v) for v in by_split.values() if v][:n]
    rest = [s for s in stems if s not in picks]
    picks += rng.sample(rest, max(0, n - len(picks)))

    fig, axes = plt.subplots(len(picks), 2, figsize=(11, 4.2 * len(picks)))
    axes = np.atleast_2d(axes)
    for row, stem in zip(axes, picks):
        info = meta["images"][stem]
        orig = load_image(RAW_IMAGES_DIR / info["source_image"])
        h, w = orig.shape[:2]
        vis_o = orig.copy()
        for x0, y0, x1, y1 in _voc_boxes_in_image_frame(stem, w, h).round().astype(int):
            cv2.rectangle(vis_o, (x0, y0), (x1, y1), (0, 255, 0), max(2, w // 200))

        proc = cv2.imread(str(yolo_dir / "images" / info["split"] / f"{stem}.png"))
        ph, pw = proc.shape[:2]
        _, yolo = read_yolo_label(yolo_dir / "labels" / info["split"] / f"{stem}.txt")
        vis_p = proc.copy()
        for x0, y0, x1, y1 in yolo_to_boxes(yolo, pw, ph).round().astype(int):
            cv2.rectangle(vis_p, (x0, y0), (x1, y1), (0, 0, 255), 2)

        row[0].imshow(cv2.cvtColor(vis_o, cv2.COLOR_BGR2RGB))
        row[0].set_title(f"{stem} — original {w}x{h}, boîte VOC")
        row[1].imshow(cv2.cvtColor(vis_p, cv2.COLOR_BGR2RGB))
        row[1].set_title(f"{stem} [{info['split']}] — prétraitée {pw}x{ph}, label YOLO")
        for ax in row:
            ax.axis("off")

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=110)
    plt.close(fig)
    return out_path


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--yolo-dir", type=Path, default=YOLO_DIR)
    p.add_argument("--n", type=int, default=3)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, default=OUTPUTS_DIR / "yolo_labels_check.png")
    a = p.parse_args(argv)

    meta = json.loads((a.yolo_dir / "meta.json").read_text())
    report = numeric_check(meta, a.yolo_dir)
    print(
        f"[num] {report['images_checked']} images — écart max VOC vs YOLO (repère original) : "
        f"{report['max_abs_error_px']:.3f} px (moyenne des max : {report['mean_max_error_px']:.3f} px), "
        f"nombre de boîtes différent : {len(report['box_count_mismatch'])}"
    )
    leaks = leakage_check(meta)
    print(f"[fuite] groupes de copies à cheval sur train et val : {len(leaks)} {leaks[:5]}")
    out = visual_check(meta, a.yolo_dir, a.n, a.seed, a.out)
    print(f"[vis] figure enregistrée : {out}")
    ok = report["max_abs_error_px"] < 1.0 and not report["box_count_mismatch"] and not leaks
    print("[OK] conversion cohérente" if ok else "[ÉCHEC] incohérence détectée")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
