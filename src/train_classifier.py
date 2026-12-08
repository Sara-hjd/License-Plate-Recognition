"""Phase 3b — Classifieurs de caractères : K-NN et SVM, sur pixels bruts et sur HOG.

Entrée : data/chars/dataset_<source>.npz (src.build_char_dataset)

Plan d'expériences : {K-NN, SVM} x {pixels bruts, HOG} = 4 combinaisons.
    - Réglage des hyperparamètres par GridSearchCV sur le TRAIN uniquement, avec une
      validation croisée PAR GROUPES (GroupKFold, 5 plis) : les caractères d'une même
      photo (et de ses copies) sont toujours dans le même pli.
    - Le meilleur modèle est choisi sur le score de validation croisée, PAS sur le test :
      le test reste intact jusqu'au bout et ne sert qu'à mesurer.
    - Évaluation finale sur le test (photos jamais vues).

Sorties (préfixe = source : outputs/classifier_<source>_...) :
    ..._results.json / ..._results.md   tableau des 4 combinaisons
    ..._confusion.png                    matrice de confusion du meilleur modèle (test)
    ..._confused_pairs.json              paires les plus confondues
    ..._errors.png                       exemples d'erreurs (vrai -> prédit)
    models/char_classifier.joblib        meilleur modèle (models/char_classifier_<source>.joblib
                                         pour une source autre que « annotations »)

Usage :
    python -m src.train_classifier                       # dataset_annotations.npz
    python -m src.train_classifier --source reference    # test du code
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.features import FEATURE_KINDS, extract_features, hog_params
from src.paths import CHARS_DIR, MODELS_DIR, OUTPUTS_DIR

CLASSIFIERS = ("knn", "svm")
FEATURE_LABELS = {"raw": "pixels bruts", "hog": "HOG"}
CLF_LABELS = {"knn": "K-NN", "svm": "SVM"}

# k : nombre de voisins qui votent ; weights="distance" : un voisin proche pèse plus lourd.
# C : tolérance aux erreurs d'entraînement (petit = marge large et souple, grand = colle aux données).
# gamma (noyau RBF) : rayon d'influence d'un exemple (petit = frontières douces, grand = frontières tortueuses).
PARAM_GRIDS = {
    "knn": {"clf__n_neighbors": [1, 3, 5, 7, 9], "clf__weights": ["uniform", "distance"]},
    "svm": [
        {"clf__kernel": ["linear"], "clf__C": [0.01, 0.1, 1, 10]},
        {"clf__kernel": ["rbf"], "clf__C": [1, 10, 100], "clf__gamma": ["scale", 0.0003, 0.001, 0.003, 0.01]},
    ],
}


def build_pipeline(clf_name: str) -> Pipeline:
    """K-NN : pas de mise à l'échelle (pixels déjà dans [0, 1], HOG déjà normalisé par blocs).
    SVM : StandardScaler (moyenne 0, écart-type 1 par dimension), car C et gamma en dépendent."""
    if clf_name == "knn":
        return Pipeline([("clf", KNeighborsClassifier())])
    if clf_name == "svm":
        return Pipeline([("scaler", StandardScaler()), ("clf", SVC())])
    raise ValueError(clf_name)


def load_dataset(path: Path) -> dict:
    d = np.load(path)
    return {k: d[k] for k in d.files}


def run(source: str = "annotations", n_splits: int = 5) -> dict:
    data = load_dataset(CHARS_DIR / f"dataset_{source}.npz")
    tr, te = data["split"] == "train", data["split"] == "test"
    y_tr, y_te, g_tr = data["y"][tr], data["y"][te], data["groups"][tr]
    k = min(n_splits, len(set(g_tr)))
    cv = GroupKFold(n_splits=k)
    print(f"[data] {source} : train {tr.sum()} caractères ({len(set(g_tr))} photos), test {te.sum()} ; "
          f"validation croisée GroupKFold à {k} plis")

    results, fitted = [], {}
    for kind in FEATURE_KINDS:
        F = extract_features(data["X"], kind)
        F_tr, F_te = F[tr], F[te]
        for clf_name in CLASSIFIERS:
            t0 = time.time()
            gs = GridSearchCV(build_pipeline(clf_name), PARAM_GRIDS[clf_name], cv=cv, scoring="accuracy",
                              n_jobs=-1, error_score=np.nan)
            gs.fit(F_tr, y_tr, groups=g_tr)
            pred = gs.predict(F_te)
            i = gs.best_index_
            res = {
                "classifieur": CLF_LABELS[clf_name], "features": FEATURE_LABELS[kind], "clf": clf_name, "kind": kind,
                "dimensions": int(F.shape[1]),
                "cv_accuracy": round(float(gs.best_score_), 4),
                "cv_std": round(float(gs.cv_results_["std_test_score"][i]), 4),
                "test_accuracy": round(float(accuracy_score(y_te, pred)), 4) if te.any() else None,
                "best_params": {p.replace("clf__", ""): v for p, v in gs.best_params_.items()},
                "duree_s": round(time.time() - t0, 1),
            }
            results.append(res)
            fitted[(clf_name, kind)] = (gs.best_estimator_, pred)
            print(f"  {res['classifieur']:4s} + {res['features']:12s} : CV {res['cv_accuracy']:.3f} "
                  f"(± {res['cv_std']:.3f}) | test {res['test_accuracy']} | {res['best_params']} | {res['duree_s']} s")

    best = max(results, key=lambda r: r["cv_accuracy"])
    model, pred = fitted[(best["clf"], best["kind"])]
    prefix = OUTPUTS_DIR / f"classifier_{source}"
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    write_table(results, best, prefix)
    pairs = confused_pairs(y_te, pred)
    Path(f"{prefix}_confused_pairs.json").write_text(json.dumps(pairs, indent=2, ensure_ascii=False), encoding="utf-8")
    plot_confusion(y_te, pred, Path(f"{prefix}_confusion.png"), f"{best['classifieur']} + {best['features']}")
    plot_errors(data["X"][te], y_te, pred, data["crops"][te], pairs, Path(f"{prefix}_errors.png"))

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    model_path = MODELS_DIR / ("char_classifier.joblib" if source == "annotations" else f"char_classifier_{source}.joblib")
    joblib.dump({"model": model, "features": best["kind"], "size": int(data["X"].shape[1]),
                 "hog_params": hog_params(int(data["X"].shape[1])), "classes": sorted(map(str, set(y_tr))),
                 "cv_accuracy": best["cv_accuracy"], "test_accuracy": best["test_accuracy"],
                 "best_params": best["best_params"], "dataset": f"dataset_{source}.npz"}, model_path)
    print(f"[best] {best['classifieur']} + {best['features']} (choisi sur la validation croisée) -> {model_path}")
    print("[paires] les plus confondues sur le test :", [f"{p['vrai']}->{p['predit']} ({p['n']})" for p in pairs[:8]])
    return {"results": results, "best": best, "model": str(model_path)}


def write_table(results: list[dict], best: dict, prefix: Path) -> None:
    Path(f"{prefix}_results.json").write_text(json.dumps({"results": results, "best": best}, indent=2,
                                                          ensure_ascii=False), encoding="utf-8")
    lines = ["| Classifieur | Features | Dimensions | Accuracy CV (± écart-type) | Accuracy test | Meilleurs hyperparamètres |",
             "|---|---|---|---|---|---|"]
    for r in results:
        star = " **(meilleur en CV)**" if r is best else ""
        lines.append(f"| {r['classifieur']} | {r['features']} | {r['dimensions']} | {r['cv_accuracy']:.3f} "
                     f"(± {r['cv_std']:.3f}){star} | {r['test_accuracy']} | {r['best_params']} |")
    Path(f"{prefix}_results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def confused_pairs(y_true: np.ndarray, y_pred: np.ndarray) -> list[dict]:
    c = Counter((t, p) for t, p in zip(y_true, y_pred) if t != p)
    return [{"vrai": t, "predit": p, "n": n} for (t, p), n in c.most_common()]


def plot_confusion(y_true: np.ndarray, y_pred: np.ndarray, out: Path, title: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    labels = sorted(set(y_true) | set(y_pred), key=lambda s: (s.isalpha(), s))
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    blues = LinearSegmentedColormap.from_list("seq", ["#ffffff", "#cce3fd", "#84b9f3", "#257de0", "#0e3d7e"])
    n = len(labels)
    fig, ax = plt.subplots(figsize=(max(5, 0.32 * n + 2), max(4.5, 0.32 * n + 1.5)))
    ax.imshow(cm, cmap=blues)
    for i in range(n):
        for j in range(n):
            if cm[i, j]:
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=7,
                        color="white" if cm[i, j] > cm.max() * 0.55 else "#191919")
    ax.set_xticks(range(n), labels, fontsize=8)
    ax.set_yticks(range(n), labels, fontsize=8)
    ax.set_xlabel("classe prédite")
    ax.set_ylabel("vraie classe")
    ax.set_title(f"Matrice de confusion (test) — {title}\nhors diagonale = erreurs", loc="left", fontsize=10)
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    plt.close(fig)


def plot_errors(X: np.ndarray, y_true: np.ndarray, y_pred: np.ndarray, crops: np.ndarray, pairs: list[dict],
                out: Path, n_pairs: int = 8, per_pair: int = 6) -> None:
    """Une ligne par paire confondue (les plus fréquentes) : exemples d'erreurs avec leur plaque."""
    import cv2
    rows = pairs[:n_pairs]
    if not rows:
        return
    s, scale, label_w = X.shape[1], 3, 140
    cell = s * scale + 26
    sheet = np.full((len(rows) * cell, label_w + per_pair * (s * scale + 70)), 255, np.uint8)
    for r, p in enumerate(rows):
        y0 = r * cell
        cv2.putText(sheet, f"{p['vrai']} -> {p['predit']} ({p['n']})", (6, y0 + cell // 2 + 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, 0, 2)
        idx = np.flatnonzero((y_true == p["vrai"]) & (y_pred == p["predit"]))[:per_pair]
        for k, i in enumerate(idx):
            x0 = label_w + k * (s * scale + 70)
            sheet[y0 + 2: y0 + 2 + s * scale, x0: x0 + s * scale] = cv2.resize(X[i], (s * scale, s * scale),
                                                                                interpolation=cv2.INTER_NEAREST)
            cv2.putText(sheet, Path(str(crops[i])).stem, (x0, y0 + s * scale + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.4, 0, 1)
    cv2.imwrite(str(out), sheet)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source", choices=["annotations", "reference"], default="annotations")
    p.add_argument("--folds", type=int, default=5)
    a = p.parse_args(argv)
    run(a.source, a.folds)
    return 0


if __name__ == "__main__":
    sys.exit(main())
