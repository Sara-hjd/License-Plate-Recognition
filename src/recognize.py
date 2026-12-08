"""Phase 4 — Inférence complète : photo -> texte de la plaque.

    photo ─► prétraitement (320x320 letterbox) ─► YOLOv8n ─► plaque recadrée (marge 25 %)
          ─► segmentation des caractères (contours) ─► 20x20 ─► features ─► classifieur
          ─► correction par format de pays (optionnelle) ─► « MH20EE7598 »

Démo (affiche la photo avec la boîte et le texte, et l'enregistre dans outputs/) :
    python -m src.recognize --image data/raw/images/Cars0.png
    python -m src.recognize --image ma_photo.jpg --no-show

Évaluation sur les photos de validation du détecteur (jamais vues à l'entraînement) :
    python -m src.recognize --evaluate --source provisional

Sorties de l'évaluation (outputs/recognize_<source>_...) : _results.json/.md (métriques avec et
sans correction), _plates.csv (une ligne par plaque), _successes.png et _failures.png (avec la
cause de chaque échec : détection, segmentation ou classification).
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import joblib
import numpy as np

from src.detect_plate import DEFAULT_CONF, PLATES_DIR as DET_DIR, _iou, detect_plates, load_detector
from src.features import extract_features, normalize_char
from src.paths import MODELS_DIR, OUTPUTS_DIR, RAW_IMAGES_DIR, YOLO_DIR
from src.preprocessing import load_image
from src.segment_chars import Segmentation, segment_plate

# --------------------------------------------------------------------------- #
# Formats de plaques connus (correction lettre <-> chiffre)
# --------------------------------------------------------------------------- #
# L = lettre, D = chiffre. Inde : État (2 lettres) + district (1-2 chiffres) + série (0-3 lettres)
# + numéro (4 chiffres), ex. KL01CA2555, DL3CAB1234. Royaume-Uni (depuis 2001) : LLDDLLL, ex. VX54FVL.
INDIAN_STATES = {
    "AN", "AP", "AR", "AS", "BR", "CG", "CH", "DD", "DL", "DN", "GA", "GJ", "HP", "HR", "JH", "JK", "KA",
    "KL", "LA", "LD", "MH", "ML", "MN", "MP", "MZ", "NL", "OD", "OR", "PB", "PY", "RJ", "SK", "TN", "TR",
    "TS", "UK", "UP", "WB",
}
FORMATS = {
    "Inde": ["LL" + "D" * d + "L" * s + "DDDD" for d in (1, 2) for s in (0, 1, 2, 3)],
    "Royaume-Uni": ["LLDDLLL"],
}
MAX_CONFLICTS = 2  # au-delà, la plaque n'est probablement pas de ce format : on ne touche à rien
# Paires lettre/chiffre qui se ressemblent : on ne remplace un caractère que par un « sosie ».
# (Sans cette règle, une plaque mal découpée pouvait voir un J devenir 2 ou un 9 devenir D.)
LOOKALIKES = {"0": "ODQ", "1": "ILJT", "2": "Z", "4": "A", "5": "S", "6": "G", "7": "T", "8": "B"}
SIMILAR = {(d, l) for d, ls in LOOKALIKES.items() for l in ls} | {(l, d) for d, ls in LOOKALIKES.items() for l in ls}


@dataclass
class PlateReading:
    box: tuple[int, int, int, int]  # boîte avec marge, dans l'image originale
    raw_box: tuple[float, float, float, float]  # boîte prédite par YOLO, sans marge
    confidence: float
    raw_text: str  # sortie du classifieur, caractère par caractère
    text: str  # après correction par format (= raw_text si aucune correction)
    format: str = ""  # format reconnu (« Inde », « Royaume-Uni ») ou ""
    corrected: list[int] = field(default_factory=list)  # positions modifiées par la correction
    seg: Segmentation | None = None
    crop: np.ndarray | None = None


# --------------------------------------------------------------------------- #
# Chargement
# --------------------------------------------------------------------------- #
def default_classifier_path() -> Path:
    """Le modèle entraîné sur les vraies annotations s'il existe, sinon le modèle provisoire."""
    for name in ("char_classifier.joblib", "char_classifier_provisional.joblib"):
        if (MODELS_DIR / name).exists():
            return MODELS_DIR / name
    raise FileNotFoundError("Aucun classifieur dans models/ : lancez python -m src.run_all --source provisional")


def load_classifier(path: Path | None = None) -> dict:
    path = Path(path) if path else default_classifier_path()
    clf = joblib.load(path)
    clf["path"] = str(path)
    return clf


def preprocess_config() -> dict:
    """Même prétraitement qu'à l'entraînement du détecteur (data/yolo/meta.json), sinon valeurs par défaut."""
    meta = YOLO_DIR / "meta.json"
    return json.loads(meta.read_text())["config"] if meta.exists() else {}


# --------------------------------------------------------------------------- #
# Classification et correction
# --------------------------------------------------------------------------- #
def class_scores(clf: dict, chars: list[np.ndarray]) -> tuple[list[str], np.ndarray]:
    """Classe prédite et score de chaque classe (colonnes = clf['classes']) pour chaque caractère."""
    if not chars:
        return [], np.zeros((0, len(clf["classes"])))
    X = np.stack([normalize_char(c, clf["size"]) for c in chars])
    F = extract_features(X, clf["features"])
    model = clf["model"]
    scores = model.decision_function(F) if hasattr(model, "decision_function") else model.predict_proba(F)
    return [str(p) for p in model.predict(F)], np.asarray(scores)


def _kind(ch: str) -> str:
    return "D" if ch.isdigit() else "L"


def _best_of_kind(scores: np.ndarray, classes: list[str], kind: str, current: str) -> str | None:
    """Classe du type demandé la plus probable parmi les sosies de `current` (None s'il n'y en a pas)."""
    allowed = [i for i, c in enumerate(classes) if _kind(c) == kind and (current, c) in SIMILAR]
    return classes[max(allowed, key=lambda i: scores[i])] if allowed else None


def correct_by_format(text: str, scores: np.ndarray, classes: list[str]) -> tuple[str, str, list[int]]:
    """Corrige les confusions lettre/chiffre (0/O, 1/I, 8/B, 5/S...) quand la plaque suit un format connu.

    Règles prudentes : (1) si le texte respecte déjà un format, on ne change rien ; (2) on cherche
    les gabarits de même longueur avec au plus MAX_CONFLICTS positions du mauvais type ; (3) pour
    l'Inde, les 2 premières lettres doivent former un code d'État ; (4) si plusieurs gabarits
    donnent des corrections différentes, on s'abstient ; (5) un caractère n'est remplacé que par
    un sosie (LOOKALIKES : 0/O, 1/I, 8/B...) ; parmi les sosies du bon type, on prend le plus
    probable selon le classifieur.
    """
    n, kinds = len(text), [_kind(c) for c in text]
    candidates = []
    for name, patterns in FORMATS.items():
        for pat in patterns:
            if len(pat) != n:
                continue
            conflicts = [i for i in range(n) if kinds[i] != pat[i]]
            if not conflicts:
                if name != "Inde" or text[:2] in INDIAN_STATES:
                    return text, name, []
                continue
            if len(conflicts) > MAX_CONFLICTS:
                continue
            new = [_best_of_kind(scores[i], classes, pat[i], text[i]) if i in conflicts else text[i] for i in range(n)]
            if None in new:
                continue  # un caractère du mauvais type n'a pas de sosie : ce n'est pas une simple confusion
            new = "".join(new)
            if name == "Inde" and new[:2] not in INDIAN_STATES:
                continue
            candidates.append((len(conflicts), new, name, conflicts))
    if not candidates:
        return text, "", []
    best = min(c[0] for c in candidates)
    top = {c[1] for c in candidates if c[0] == best}
    if len(top) > 1:
        return text, "", []  # égalité entre corrections différentes : on ne choisit pas au hasard
    _, new, name, conflicts = next(c for c in candidates if c[0] == best)
    return new, name, conflicts


# --------------------------------------------------------------------------- #
# Pipeline
# --------------------------------------------------------------------------- #
def read_plate(crop: np.ndarray, clf: dict, correct: bool = True) -> tuple[str, str, str, list[int], Segmentation]:
    """Plaque recadrée -> (texte brut, texte final, format, positions corrigées, segmentation)."""
    seg = segment_plate(crop)
    preds, scores = class_scores(clf, seg.chars)
    raw = "".join(preds)
    if correct and raw:
        text, fmt, pos = correct_by_format(raw, scores, clf["classes"])
    else:
        text, fmt, pos = raw, "", []
    return raw, text, fmt, pos, seg


def recognize_image(image: np.ndarray, detector, clf: dict, conf: float = DEFAULT_CONF, correct: bool = True,
                    cfg: dict | None = None) -> list[PlateReading]:
    """Photo BGR -> une lecture par plaque détectée (triées par confiance décroissante)."""
    out = []
    for det in detect_plates(detector, image, conf=conf, preprocess_cfg=cfg if cfg is not None else preprocess_config()):
        raw, text, fmt, pos, seg = read_plate(det.crop, clf, correct)
        out.append(PlateReading(det.box, det.raw_box, det.confidence, raw, text, fmt, pos, seg, det.crop))
    return out


def draw_readings(image: np.ndarray, readings: list[PlateReading], tag: str = "") -> np.ndarray:
    """Boîte verte + texte lu sur fond vert au-dessus de chaque plaque."""
    k = max(1.0, 900 / image.shape[1])  # les petites photos sont agrandies pour que le texte reste lisible
    img = cv2.resize(image, None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC) if k > 1 else image.copy()
    W = img.shape[1]
    scale = W / 900
    th = max(2, round(scale * 2))
    for r in readings:
        x0, y0, x1, y1 = (int(v * k) for v in r.raw_box)
        cv2.rectangle(img, (x0, y0), (x1, y1), (60, 200, 60), th)
        label = f"{r.text or '?'}  ({r.confidence:.2f})"
        (tw, tht), base = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, scale, th)
        lx = max(0, min(x0, W - tw - 6))
        ty = y0 - 6 if y0 - tht - base - 6 > 0 else y1 + tht + 6
        cv2.rectangle(img, (lx, ty - tht - base), (lx + tw + 6, ty + base), (60, 200, 60), -1)
        cv2.putText(img, label, (lx + 3, ty), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), th)
    if tag:
        (tw, tht), base = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.6 * scale, 2)
        cv2.rectangle(img, (0, img.shape[0] - tht - base - 14), (tw + 16, img.shape[0]), (255, 255, 255), -1)
        cv2.putText(img, tag, (8, img.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6 * scale, (0, 0, 200), 2)
    return img


# --------------------------------------------------------------------------- #
# Évaluation
# --------------------------------------------------------------------------- #
def edit_distance(a: str, b: str) -> int:
    """Distance de Levenshtein : nombre minimal d'insertions, suppressions et substitutions."""
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def metrics(rows: list[dict], key: str) -> dict:
    """Précision par caractère = 1 - (somme des distances d'édition / nombre de vrais caractères)."""
    if not rows:
        return {}
    n_chars = sum(len(r["verite"]) for r in rows)
    eds = [edit_distance(r[key], r["verite"]) for r in rows]
    return {
        "plaques": len(rows),
        "caracteres": n_chars,
        "precision_caractere": round(max(0.0, 1 - sum(eds) / n_chars), 4),
        "plaques_exactes": sum(e == 0 for e in eds),
        "plaques_exactes_pct": round(100 * sum(e == 0 for e in eds) / len(rows), 1),
        "distance_edition_moyenne": round(float(np.mean(eds)), 2),
    }


def evaluation_plates(source: str, include_copies: bool = False) -> list[dict]:
    """Plaques des photos de VALIDATION du détecteur dont le texte est connu (statut « valide »)."""
    from src.build_char_dataset import plate_truth_csv
    with open(plate_truth_csv(source), newline="", encoding="utf-8") as f:
        truth = {r["crop"]: r for r in csv.DictReader(f)}
    dets = json.loads((DET_DIR / "detections_all.json").read_text())
    out = []
    for img in dets["images"]:
        if img["split"] != "val":
            continue
        for d in img["detections"]:
            t = truth.get(d["crop"])
            if t and t["statut"] == "valide" and t["texte"] and (include_copies or not t["copie_de"]):
                out.append({"image": img["image"], "crop": d["crop"], "verite": t["texte"],
                            "box": d["box_original"], "segmentation_annotee": t["segmentation_ok"]})
    return out


def missed_gt_plates() -> int:
    """Vraies plaques (XML) des photos de val qu'aucune détection ne recouvre (IoU < 0,5)."""
    dets = json.loads((DET_DIR / "detections_all.json").read_text())
    return sum(max(0, i["n_gt"] - sum(1 for d in i["detections"] if (d["iou_with_gt"] or 0) >= 0.5))
               for i in dets["images"] if i["split"] == "val")


def evaluate(source: str = "provisional", classifier: Path | None = None, conf: float = DEFAULT_CONF) -> dict:
    from src.build_char_dataset import source_tag
    tag = source_tag(source)
    clf = load_classifier(classifier)
    detector = load_detector()
    cfg = preprocess_config()
    plates = evaluation_plates(source)
    print(f"[eval] {len(plates)} plaques de val (copies exclues) avec un texte {source}"
          + (f"   *** {tag} ***" if tag else ""))
    print(f"[eval] classifieur : {clf['path']} ({clf['features']}, variante {clf.get('augment', 'none')})")
    rows, panels = [], []
    cache: dict[str, tuple] = {}
    for p in plates:
        if p["image"] not in cache:
            image = load_image(RAW_IMAGES_DIR / f"{p['image']}.png")
            cache[p["image"]] = (image, recognize_image(image, detector, clf, conf, correct=True, cfg=cfg))
        _, readings = cache[p["image"]]
        ious = [_iou(r.raw_box, p["box"]) for r in readings]
        r = readings[int(np.argmax(ious))] if ious and max(ious) >= 0.5 else None
        row = {"image": p["image"], "crop": p["crop"], "verite": p["verite"],
               "lu_brut": r.raw_text if r else "", "lu": r.text if r else "",
               "format": r.format if r else "", "positions_corrigees": r.corrected if r else [],
               "n_segmentes": len(r.seg.boxes) if r else 0}
        if r is None:
            cause = "détection"
        elif row["lu"] == p["verite"]:
            cause = ""
        elif row["n_segmentes"] != len(p["verite"]) or p["segmentation_annotee"] == "0":
            cause = "segmentation"
        else:
            cause = "classification"
        row["cause_echec"] = cause
        rows.append(row)
        panels.append((row, r))

    res = {
        "avertissement": tag, "source": source, "classifieur": Path(clf["path"]).name, "features": clf["features"],
        "variante": clf.get("augment", "none"),
        "sans_correction": metrics(rows, "lu_brut"), "avec_correction": metrics(rows, "lu"),
        "corrections_appliquees": sum(1 for r in rows if r["positions_corrigees"]),
        "corrections_utiles": sum(1 for r in rows if r["positions_corrigees"]
                                  and edit_distance(r["lu"], r["verite"]) < edit_distance(r["lu_brut"], r["verite"])),
        "corrections_nuisibles": sum(1 for r in rows if r["positions_corrigees"]
                                     and edit_distance(r["lu"], r["verite"]) > edit_distance(r["lu_brut"], r["verite"])),
        "causes_echec": {c: sum(r["cause_echec"] == c for r in rows)
                         for c in ("détection", "segmentation", "classification")},
        "vraies_plaques_val_non_detectees": missed_gt_plates(),
    }
    # Plaques bien découpées : isole l'effet du classifieur.
    seg_ok = [r for r in rows if r["cause_echec"] not in ("détection", "segmentation")]
    res["plaques_bien_decoupees"] = metrics(seg_ok, "lu")
    prefix = OUTPUTS_DIR / f"recognize_{source}"
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    Path(f"{prefix}_results.json").write_text(json.dumps({**res, "plaques": rows}, indent=2, ensure_ascii=False),
                                              encoding="utf-8")
    with open(f"{prefix}_plates.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    write_table(res, Path(f"{prefix}_results.md"), tag)
    gallery([pr for pr in panels if not pr[0]["cause_echec"]], Path(f"{prefix}_successes.png"),
            "Plaques lues correctement", tag)
    gallery([pr for pr in panels if pr[0]["cause_echec"]], Path(f"{prefix}_failures.png"),
            "Plaques mal lues (cause de l'echec)", tag)
    for k in ("sans_correction", "avec_correction", "plaques_bien_decoupees"):
        print(f"[{k}] {res[k]}")
    print(f"[causes] {res['causes_echec']} ; corrections : {res['corrections_appliquees']} appliquées, "
          f"{res['corrections_utiles']} utiles, {res['corrections_nuisibles']} nuisibles")
    return res


def write_table(res: dict, out: Path, tag: str) -> None:
    head = [f"> **{tag}**", ""] if tag else []
    lines = head + ["| | Plaques | Précision par caractère | Plaques entièrement correctes | Distance d'édition moyenne |",
                    "|---|---|---|---|---|"]
    for k, label in (("sans_correction", "Sans correction par format"), ("avec_correction", "Avec correction par format"),
                     ("plaques_bien_decoupees", "Plaques bien découpées seulement (avec correction)")):
        m = res[k]
        if m:
            lines.append(f"| {label} | {m['plaques']} | {m['precision_caractere']:.3f} | {m['plaques_exactes']} "
                         f"({m['plaques_exactes_pct']} %) | {m['distance_edition_moyenne']} |")
    c = res["causes_echec"]
    lines += ["", f"Causes d'échec : détection {c['détection']}, segmentation {c['segmentation']}, "
              f"classification {c['classification']}. Vraies plaques de val jamais détectées : "
              f"{res['vraies_plaques_val_non_detectees']} (hors évaluation : aucune n'a de texte lisible).",
              f"Corrections par format : {res['corrections_appliquees']} appliquées, {res['corrections_utiles']} "
              f"utiles, {res['corrections_nuisibles']} nuisibles."]
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _panel(row: dict, r: PlateReading | None, width: int = 420) -> np.ndarray:
    """Plaque segmentée (boîtes rouges) + vérité, lecture et cause."""
    h_img = 90
    if r is not None:
        img = r.seg.resized.copy()
        for x, y, w, h in r.seg.boxes:
            cv2.rectangle(img, (x, y), (x + w, y + h), (0, 0, 255), 3)
        img = cv2.resize(img, (min(width, round(img.shape[1] * h_img / img.shape[0])), h_img))
    else:
        img = np.full((h_img, width, 3), 230, np.uint8)
        cv2.putText(img, "aucune detection", (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 200), 2)
    panel = np.full((h_img + 62, width, 3), 255, np.uint8)
    panel[: img.shape[0], : img.shape[1]] = img
    cv2.putText(panel, f"verite : {row['verite']}", (4, h_img + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
    read = row["lu"] + (f"  (brut {row['lu_brut']})" if row["lu"] != row["lu_brut"] else "")
    color = (0, 140, 0) if not row["cause_echec"] else (0, 0, 200)
    cv2.putText(panel, f"lu     : {read}", (4, h_img + 36), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
    info = f"{row['crop']}" + (f"  ->  echec : {row['cause_echec'].replace('é', 'e')}" if row["cause_echec"] else "")
    cv2.putText(panel, info, (4, h_img + 54), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (60, 60, 60), 1)
    return panel


def gallery(items: list, out: Path, title: str, tag: str = "", cols: int = 3, max_items: int = 18) -> None:
    if not items:
        return
    panels = [_panel(row, r) for row, r in items[:max_items]]
    ph, pw = panels[0].shape[:2]
    nrows = (len(panels) + cols - 1) // cols
    top = 50
    sheet = np.full((top + nrows * (ph + 10), cols * (pw + 10), 3), 255, np.uint8)
    cv2.putText(sheet, f"{title} : {len(items)}", (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
    if tag:
        cv2.putText(sheet, tag.replace("—", "-"), (6, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 200), 1)
    for k, p in enumerate(panels):
        y0, x0 = top + (k // cols) * (ph + 10), (k % cols) * (pw + 10)
        sheet[y0: y0 + ph, x0: x0 + pw] = p
    cv2.imwrite(str(out), sheet)


# --------------------------------------------------------------------------- #
# Démo
# --------------------------------------------------------------------------- #
def demo(image_path: Path, classifier: Path | None, conf: float, correct: bool, show: bool) -> list[PlateReading]:
    image = load_image(image_path)
    clf = load_classifier(classifier)
    tag = "PROVISOIRE - classifieur entraine sur des annotations non relues" \
        if clf.get("source") == "provisional" else ""
    readings = recognize_image(image, load_detector(), clf, conf, correct)
    if tag:
        print(f"*** {tag} ***")
    if not readings:
        print("Aucune plaque détectée.")
    for i, r in enumerate(readings):
        extra = f" (brut {r.raw_text}, corrigé selon le format {r.format})" if r.corrected else ""
        print(f"plaque {i + 1} : {r.text or '?'}{extra} | confiance {r.confidence:.2f} | {len(r.seg.boxes)} caractères")
    out = OUTPUTS_DIR / f"recognize_{Path(image_path).stem}.png"
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    drawn = draw_readings(image, readings, tag)
    cv2.imwrite(str(out), drawn)
    print(f"Image annotée : {out}")
    if show:
        import matplotlib.pyplot as plt
        plt.figure(figsize=(9, 6))
        plt.imshow(cv2.cvtColor(drawn, cv2.COLOR_BGR2RGB))
        plt.title(" | ".join(r.text or "?" for r in readings) or "aucune plaque")
        plt.axis("off")
        plt.tight_layout()
        plt.show()
    return readings


def main(argv: list[str] | None = None) -> int:
    from src.build_char_dataset import SOURCES
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--image", type=Path, help="photo à lire (démo)")
    p.add_argument("--evaluate", action="store_true", help="évalue le pipeline sur les photos de validation")
    p.add_argument("--source", choices=[s for s in SOURCES if s != "reference"], default="provisional",
                   help="vérité utilisée pour --evaluate")
    p.add_argument("--classifier", type=Path, default=None,
                   help="modèle joblib (défaut : models/char_classifier.joblib, sinon la version provisoire)")
    p.add_argument("--conf", type=float, default=DEFAULT_CONF)
    p.add_argument("--no-correction", action="store_true", help="désactive la correction par format de pays")
    p.add_argument("--no-show", action="store_true", help="n'ouvre pas de fenêtre (enregistre seulement l'image)")
    a = p.parse_args(argv)
    if a.evaluate:
        evaluate(a.source, a.classifier, a.conf)
    elif a.image:
        demo(a.image, a.classifier, a.conf, not a.no_correction, not a.no_show)
    else:
        p.error("donnez --image <chemin> ou --evaluate")
    return 0


if __name__ == "__main__":
    sys.exit(main())
