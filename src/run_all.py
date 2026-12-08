"""Refait les étapes 3 et 4 d'un seul coup, à partir des annotations de plaques.

    1. vérité par plaque : fusion de plates_sara.csv + plates_marwa.csv   (--source annotations)
                           ou annotations provisoires                      (--source provisional)
    2. dataset de caractères (src.build_char_dataset)
    3. classifieurs K-NN / SVM x pixels / HOG, variantes d'augmentation (src.train_classifier)
    4. pipeline complet évalué sur les photos de validation (src.recognize --evaluate)

Le détecteur YOLO (models/yolov8n_plate.pt) et les recadrages (data/plates/) doivent déjà exister :
ils viennent des étapes 1 et 2 (src.convert_voc_to_yolo, src.train_detector, src.detect_plate).

Usage :
    python -m src.run_all --source annotations     # quand l'annotation est finie
    python -m src.run_all --source provisional     # en attendant (résultats PROVISOIRES)
"""

from __future__ import annotations

import argparse
import sys
import time

from src.build_char_dataset import build, source_tag
from src.paths import MODELS_DIR
from src.recognize import evaluate
from src.train_classifier import run as train


def run_all(source: str, folds: int = 5, augment: str = "auto") -> dict:
    t0 = time.time()
    tag = source_tag(source)
    banner = f"   *** {tag} ***" if tag else ""
    print(f"=== 1-2. Vérité par plaque et dataset de caractères ({source}){banner}")
    data = build(source)
    print(f"\n=== 3. Classifieurs ({source}){banner}")
    clf = train(source, folds, augment)
    print(f"\n=== 4. Pipeline complet sur les photos de validation ({source}){banner}")
    model = MODELS_DIR / ("char_classifier.joblib" if source == "annotations" else f"char_classifier_{source}.joblib")
    rec = evaluate(source, model)
    best = clf["best"]
    m = rec["avec_correction"]
    print(f"\n=== Résumé ({time.time() - t0:.0f} s){banner}")
    print(f"  caractères : {data['train']} train / {data['test']} test ; classes rares : {len(data['classes_rares'])}")
    print(f"  meilleur classifieur (CV) : {best['classifieur']} + {best['features']}, variante {best['variante']} "
          f"-> CV {best['cv_accuracy']:.3f}, test {best['test_accuracy']}")
    print(f"  pipeline : {m['plaques']} plaques, précision caractère {m['precision_caractere']:.3f}, "
          f"{m['plaques_exactes']} exactes ({m['plaques_exactes_pct']} %), distance moyenne {m['distance_edition_moyenne']}")
    print(f"  causes d'échec : {rec['causes_echec']}")
    return {"dataset": data, "classifier": clf, "recognize": rec}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source", choices=["annotations", "provisional"], default="annotations")
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--augment", choices=["auto", "none", "aug", "aug+synth"], default="auto")
    a = p.parse_args(argv)
    run_all(a.source, a.folds, a.augment)
    return 0


if __name__ == "__main__":
    sys.exit(main())
