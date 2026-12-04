"""Conversion des annotations Pascal VOC (XML) au format YOLO, avec le prétraitement de la phase 1.

Pour chaque image de data/raw :
    1. chargement de l'image et de son XML (boîtes [xmin, ymin, xmax, ymax] en pixels) ;
    2. prétraitement (src.preprocessing) : redimensionnement 320x320 (letterbox) ; l'ouverture/
       fermeture est désactivée par défaut à cette résolution (--morph-kernel 1) ;
    3. application aux boîtes de la même transformation géométrique que l'image
       (échelle + padding du letterbox) ;
    4. écriture d'un .txt YOLO : une ligne `class x_center y_center width height`,
       coordonnées normalisées dans [0, 1] par rapport à l'image 320x320.

Découpage train/val 80/20 PAR GROUPE de copies (src.duplicates), reproductible (`--seed`) :
toutes les copies d'une même image sont du même côté. Groupes : annotations/image_groups.csv.

Sortie :
    data/yolo/
    ├── images/{train,val}/*.png   images prétraitées en 320x320
    ├── labels/{train,val}/*.txt   labels YOLO
    ├── data.yaml                  configuration du dataset pour ultralytics
    └── meta.json                  split + paramètres de redimensionnement de chaque image

Usage :
    python -m src.convert_voc_to_yolo
    python -m src.convert_voc_to_yolo --resize-mode stretch --morph-kernel 3 --seed 42
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
import sys
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

from src.duplicates import find_duplicate_groups, save_groups, summarize
from src.paths import IMG_SIZE, RAW_ANNOTATIONS_DIR, RAW_IMAGES_DIR, YOLO_DIR
from src.preprocessing import YOLO_MORPH_KERNEL, load_image, preprocess_image, transform_boxes

# Le dataset n'a qu'une classe, nommée « licence » dans les XML.
CLASSES: dict[str, int] = {"licence": 0}
IMAGE_EXTS = (".png", ".jpg", ".jpeg")


# --------------------------------------------------------------------------- #
# Lecture des XML Pascal VOC
# --------------------------------------------------------------------------- #
@dataclass
class VocObject:
    name: str
    box: tuple[float, float, float, float]  # xmin, ymin, xmax, ymax (pixels)


@dataclass
class VocAnnotation:
    filename: str
    width: int
    height: int
    objects: list[VocObject] = field(default_factory=list)


def parse_voc_xml(xml_path: str | Path) -> VocAnnotation:
    """Lit un fichier XML Pascal VOC."""
    root = ET.parse(xml_path).getroot()
    size = root.find("size")
    width = int(float(size.findtext("width", "0"))) if size is not None else 0
    height = int(float(size.findtext("height", "0"))) if size is not None else 0
    ann = VocAnnotation(filename=root.findtext("filename", ""), width=width, height=height)
    for obj in root.iter("object"):
        bb = obj.find("bndbox")
        if bb is None:
            continue
        box = tuple(float(bb.findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax"))
        ann.objects.append(VocObject(name=(obj.findtext("name") or "").strip(), box=box))
    return ann


# --------------------------------------------------------------------------- #
# Conversion de boîtes
# --------------------------------------------------------------------------- #
def boxes_to_yolo(boxes_px: np.ndarray, img_w: int, img_h: int) -> np.ndarray:
    """(N, 4) [xmin, ymin, xmax, ymax] en pixels -> (N, 4) [xc, yc, w, h] normalisés dans [0, 1]."""
    b = np.asarray(boxes_px, dtype=np.float64).reshape(-1, 4)
    xc = (b[:, 0] + b[:, 2]) / 2 / img_w
    yc = (b[:, 1] + b[:, 3]) / 2 / img_h
    w = (b[:, 2] - b[:, 0]) / img_w
    h = (b[:, 3] - b[:, 1]) / img_h
    return np.stack([xc, yc, w, h], axis=1).clip(0.0, 1.0)


def yolo_to_boxes(yolo: np.ndarray, img_w: int, img_h: int) -> np.ndarray:
    """Inverse de `boxes_to_yolo` : (N, 4) [xc, yc, w, h] normalisés -> [xmin, ymin, xmax, ymax] en pixels."""
    y = np.asarray(yolo, dtype=np.float64).reshape(-1, 4)
    xmin = (y[:, 0] - y[:, 2] / 2) * img_w
    ymin = (y[:, 1] - y[:, 3] / 2) * img_h
    xmax = (y[:, 0] + y[:, 2] / 2) * img_w
    ymax = (y[:, 1] + y[:, 3] / 2) * img_h
    return np.stack([xmin, ymin, xmax, ymax], axis=1)


def read_yolo_label(txt_path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Lit un .txt YOLO -> (classes (N,), boîtes normalisées (N, 4))."""
    rows = [line.split() for line in Path(txt_path).read_text().splitlines() if line.strip()]
    if not rows:
        return np.zeros(0, dtype=int), np.zeros((0, 4))
    arr = np.array(rows, dtype=np.float64)
    return arr[:, 0].astype(int), arr[:, 1:5]


def clean_boxes(boxes: np.ndarray, w: int, h: int, min_size: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """Remet chaque boîte dans l'ordre (min < max), la borne à l'image et retire les boîtes dégénérées.

    Retourne (boîtes conservées, masque booléen des boîtes conservées).
    """
    b = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    b = np.stack(
        [np.minimum(b[:, 0], b[:, 2]), np.minimum(b[:, 1], b[:, 3]),
         np.maximum(b[:, 0], b[:, 2]), np.maximum(b[:, 1], b[:, 3])], axis=1
    )
    b[:, [0, 2]] = b[:, [0, 2]].clip(0, w)
    b[:, [1, 3]] = b[:, [1, 3]].clip(0, h)
    keep = ((b[:, 2] - b[:, 0]) >= min_size) & ((b[:, 3] - b[:, 1]) >= min_size)
    return b[keep], keep


# --------------------------------------------------------------------------- #
# Split + conversion du dataset
# --------------------------------------------------------------------------- #
def split_by_groups(groups: dict[str, str], val_ratio: float, seed: int) -> dict[str, list[str]]:
    """Découpage train/val PAR GROUPE de copies, reproductible (graine fixe).

    Toutes les copies d'une même image vont du même côté : sinon le modèle serait évalué
    sur des images qu'il a déjà vues (fuite de données). On mélange les groupes, puis on
    remplit val groupe par groupe jusqu'à atteindre `val_ratio` des images.
    """
    members: dict[str, list[str]] = {}
    for stem, rep in groups.items():
        members.setdefault(rep, []).append(stem)
    reps = sorted(members, key=_num)
    random.Random(seed).shuffle(reps)
    target = round(len(groups) * val_ratio)
    val: list[str] = []
    for rep in reps:
        if len(val) >= target:
            break
        val.extend(members[rep])
    val_set = set(val)
    return {"train": sorted((s for s in groups if s not in val_set), key=_num), "val": sorted(val, key=_num)}


def _num(stem: str) -> int:
    digits = "".join(ch for ch in stem if ch.isdigit())
    return int(digits) if digits else 0


def _find_image(stem: str, images_dir: Path) -> Path | None:
    for ext in IMAGE_EXTS:
        p = images_dir / f"{stem}{ext}"
        if p.exists():
            return p
    return None


def write_data_yaml(out_dir: Path, names: list[str]) -> Path:
    """Écrit data.yaml pour ultralytics.

    `path` est absolu : ultralytics résout un chemin relatif par rapport à son propre
    dossier de datasets, pas par rapport au yaml. data/yolo étant régénéré sur chaque
    machine (et ignoré par git), un chemin absolu ne pose pas de problème.
    Les chaînes sont écrites en JSON, ce qui est du YAML valide et gère les espaces dans le chemin.
    """
    lines = [
        f"path: {json.dumps(str(out_dir.resolve()))}",
        "train: images/train",
        "val: images/val",
        f"nc: {len(names)}",
        f"names: {json.dumps(names)}",
    ]
    yaml_path = out_dir / "data.yaml"
    yaml_path.write_text("\n".join(lines) + "\n")
    return yaml_path


def convert_dataset(
    images_dir: Path = RAW_IMAGES_DIR,
    ann_dir: Path = RAW_ANNOTATIONS_DIR,
    out_dir: Path = YOLO_DIR,
    size: int = IMG_SIZE,
    resize_mode: str = "letterbox",
    morph_kernel: int = YOLO_MORPH_KERNEL,
    val_ratio: float = 0.2,
    seed: int = 42,
) -> dict:
    xml_paths = sorted(ann_dir.glob("*.xml"))
    if not xml_paths:
        raise FileNotFoundError(f"Aucun XML dans {ann_dir}. Lancez d'abord : python -m src.download_dataset")

    pairs = {}
    for xp in xml_paths:
        ip = _find_image(xp.stem, images_dir)
        if ip is None:
            print(f"[warn] image manquante pour {xp.name}, ignorée")
            continue
        pairs[xp.stem] = (ip, xp)

    groups = find_duplicate_groups([pairs[s][0] for s in pairs])
    splits = split_by_groups(groups, val_ratio, seed)
    split_of = {s: k for k, v in splits.items() for s in v}
    save_groups(groups, split_of)
    print(f"[info] doublons : {summarize(groups)}")

    # Seuls les sous-dossiers générés par ce script sont vidés, pour éviter qu'un
    # ancien split laisse des fichiers dans le mauvais dossier (fuite train -> val).
    for kind in ("images", "labels"):
        for split in ("train", "val"):
            d = out_dir / kind / split
            if d.exists():
                shutil.rmtree(d)
            d.mkdir(parents=True)

    stats = {"images": 0, "boxes": 0, "empty": 0, "size_mismatch": 0, "unknown_class": {}, "dropped_boxes": 0}
    meta: dict[str, dict] = {}

    for split, stems in splits.items():
        for stem in tqdm(stems, desc=f"{split:5s}"):
            img_path, xml_path = pairs[stem]
            img = load_image(img_path)
            h, w = img.shape[:2]
            ann = parse_voc_xml(xml_path)

            # Les boîtes sont exprimées dans le repère de <size> du XML. Si ce repère
            # diffère de l'image réelle, on remet les boîtes à l'échelle de l'image réelle.
            sx = w / ann.width if ann.width else 1.0
            sy = h / ann.height if ann.height else 1.0
            if (ann.width, ann.height) != (w, h):
                stats["size_mismatch"] += 1

            boxes, classes = [], []
            for obj in ann.objects:
                if obj.name not in CLASSES:
                    stats["unknown_class"][obj.name] = stats["unknown_class"].get(obj.name, 0) + 1
                    continue
                x0, y0, x1, y1 = obj.box
                boxes.append([x0 * sx, y0 * sy, x1 * sx, y1 * sy])
                classes.append(CLASSES[obj.name])

            boxes_np, keep = clean_boxes(np.array(boxes).reshape(-1, 4), w, h)
            classes_np = np.array(classes, dtype=int)[keep]
            stats["dropped_boxes"] += int((~keep).sum())

            # Prétraitement de l'image et transformation identique des boîtes.
            proc, rmeta = preprocess_image(img, size=size, resize_mode=resize_mode, morph_kernel=morph_kernel)
            boxes_new = transform_boxes(boxes_np, rmeta)
            yolo = boxes_to_yolo(boxes_new, rmeta.new_w, rmeta.new_h)

            cv2.imwrite(str(out_dir / "images" / split / f"{stem}.png"), proc)
            label_lines = [
                f"{c} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}" for c, (xc, yc, bw, bh) in zip(classes_np, yolo)
            ]
            (out_dir / "labels" / split / f"{stem}.txt").write_text("\n".join(label_lines) + ("\n" if label_lines else ""))

            stats["images"] += 1
            stats["boxes"] += len(label_lines)
            stats["empty"] += int(not label_lines)
            meta[stem] = {"split": split, "group": groups[stem], "source_image": img_path.name,
                          "resize": rmeta.to_dict()}

    yaml_path = write_data_yaml(out_dir, [n for n, _ in sorted(CLASSES.items(), key=lambda kv: kv[1])])
    summary = {
        "duplicates": summarize(groups),
        "config": {"split_by": "duplicate_groups",
            "size": size, "resize_mode": resize_mode, "morph_kernel": morph_kernel,
            "val_ratio": val_ratio, "seed": seed, "classes": CLASSES,
        },
        "counts": {s: len(v) for s, v in splits.items()},
        "stats": stats,
        "images": meta,
    }
    (out_dir / "meta.json").write_text(json.dumps(summary, indent=1))

    print(
        f"[ok] {stats['images']} images ({summary['counts']['train']} train / {summary['counts']['val']} val), "
        f"{stats['boxes']} boîtes, {stats['empty']} images sans boîte, "
        f"{stats['dropped_boxes']} boîtes dégénérées retirées, "
        f"{stats['size_mismatch']} écarts de taille XML/image"
    )
    if stats["unknown_class"]:
        print(f"[warn] classes ignorées : {stats['unknown_class']}")
    print(f"[ok] {yaml_path}")
    return summary


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--images", type=Path, default=RAW_IMAGES_DIR)
    p.add_argument("--annotations", type=Path, default=RAW_ANNOTATIONS_DIR)
    p.add_argument("--out", type=Path, default=YOLO_DIR)
    p.add_argument("--size", type=int, default=IMG_SIZE)
    p.add_argument("--resize-mode", choices=["letterbox", "stretch"], default="letterbox")
    p.add_argument("--morph-kernel", type=int, default=YOLO_MORPH_KERNEL,
                   help="Noyau impair d'ouverture/fermeture (1 = désactivé, défaut ; voir docs/explications.md).")
    p.add_argument("--val-ratio", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args(argv)
    convert_dataset(a.images, a.annotations, a.out, a.size, a.resize_mode, a.morph_kernel, a.val_ratio, a.seed)
    return 0


if __name__ == "__main__":
    sys.exit(main())
