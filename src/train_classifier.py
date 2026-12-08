"""Phase 3b — Classifieurs de caractères : K-NN et SVM, sur pixels bruts et sur HOG.

Entrée : data/chars/dataset_<source>.npz (src.build_char_dataset)

Plan d'expériences : {K-NN, SVM} x {pixels bruts, HOG} = 4 combinaisons, et 3 variantes
des données d'entraînement pour les classes rares (src.augment) :
    - « none »      : vrais caractères seulement ;
    - « aug »       : + variantes augmentées pour atteindre 40 exemples par classe ;
    - « aug+synth » : + caractères synthétiques (polices) pour les 36 classes.

Règles pour ne pas tricher :
    - Réglage des hyperparamètres par GridSearchCV sur le TRAIN uniquement, avec une
      validation croisée PAR GROUPES (GroupKFold, 5 plis sur les vrais caractères) : les
      caractères d'une même photo (et de ses copies) sont toujours dans le même pli.
    - Les exemples augmentés suivent la photo de leur original ; les synthétiques sont
      toujours côté apprentissage. Chaque pli de VALIDATION ne contient que de vrais
      caractères, comme le test.
    - Variante, classifieur et features sont choisis sur le score de validation croisée,
      PAS sur le test. Le test (vrais caractères de photos jamais vues) ne sert qu'à mesurer.

Sorties (préfixe = source : outputs/classifier_<source>_...) :
    ..._results.json / ..._results.md   tableaux (4 combinaisons + comparaison des variantes)
    ..._confusion.png                    matrice de confusion du meilleur modèle (test)
    ..._confused_pairs.json              paires les plus confondues
    ..._errors.png                       exemples d'erreurs (vrai -> prédit)
    models/char_classifier.joblib        meilleur modèle (models/char_classifier_<source>.joblib
                                         pour une source autre que « annotations »)

Usage :
    python -m src.train_classifier --source provisional        # annotations provisoires
    python -m src.train_classifier                             # vraies annotations
    python -m src.train_classifier --augment none              # forcer une variante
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

from src.augment import AUG_TARGET, SYNTH_PER_CLASS, augment_to_target, synth_chars
from src.build_char_dataset import SOURCES, source_tag
from src.features import FEATURE_KINDS, extract_features, hog_params
from src.paths import CHARS_DIR, MODELS_DIR, OUTPUTS_DIR

CLASSIFIERS = ("knn", "svm")
FEATURE_LABELS = {"raw": "pixels bruts", "hog": "HOG"}
CLF_LABELS = {"knn": "K-NN", "svm": "SVM"}
AUGMENT_CONFIGS = ("none", "aug", "aug+synth")
AUGMENT_LABELS = {"none": "vrais caractères seuls", "aug": "+ augmentation",
                  "aug+synth": "+ augmentation + synthétiques"}
SEED = 42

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


def training_set(X: np.ndarray, y: np.ndarray, g: np.ndarray, config: str, n_splits: int):
    """Données d'entraînement de la variante `config` + plis de validation croisée.

    Les n premiers exemples sont les vrais caractères. Chaque pli valide sur de vrais
    caractères seulement ; un exemple augmenté n'apprend que dans les plis où sa photo
    d'origine est côté apprentissage ; les synthétiques apprennent dans tous les plis.
    """
    rng = np.random.default_rng(SEED)
    parts_x, parts_y, origin, parent = [X], [y], ["real"] * len(y), list(g)
    info = {"vrais": int(len(y)), "augmentes": 0, "synthetiques": 0, "polices": []}
    if config in ("aug", "aug+synth"):
        xa, ya, ga = augment_to_target(X, y, g, rng, AUG_TARGET)
        parts_x.append(xa); parts_y.append(ya); origin += ["aug"] * len(ya); parent += list(ga)
        info["augmentes"] = int(len(ya))
    if config == "aug+synth":
        xs, ys, fonts = synth_chars(rng, SYNTH_PER_CLASS, X.shape[1])
        parts_x.append(xs); parts_y.append(ys); origin += ["synth"] * len(ys); parent += [""] * len(ys)
        info["synthetiques"], info["polices"] = int(len(ys)), fonts
    Xa, ya, origin, parent = np.concatenate(parts_x), np.concatenate(parts_y), np.array(origin), np.array(parent)
    n = len(y)
    k = min(n_splits, len(set(g)))
    splits = []
    for tr_real, va_real in GroupKFold(n_splits=k).split(X, y, g):
        train_groups = set(g[tr_real])
        extra = [i for i in range(n, len(ya)) if origin[i] == "synth" or parent[i] in train_groups]
        splits.append((np.concatenate([tr_real, np.array(extra, dtype=int)]), va_real))
    return Xa, ya, splits, info


def run(source: str = "annotations", n_splits: int = 5, augment: str = "auto") -> dict:
    tag = source_tag(source)
    data = load_dataset(CHARS_DIR / f"dataset_{source}.npz")
    tr, te = data["split"] == "train", data["split"] == "test"
    X_tr, y_tr, g_tr = data["X"][tr], data["y"][tr], data["groups"][tr]
    X_te, y_te = data["X"][te], data["y"][te]
    print(f"[data] {source} : train {tr.sum()} vrais caractères ({len(set(g_tr))} photos), test {te.sum()} "
          f"vrais caractères" + (f"   *** {tag} ***" if tag else ""))

    configs = AUGMENT_CONFIGS if augment == "auto" else (augment,)
    results, fitted, infos = [], {}, {}
    for config in configs:
        Xa, ya, splits, info = training_set(X_tr, y_tr, g_tr, config, n_splits)
        infos[config] = info
        print(f"[{config}] apprentissage : {info['vrais']} vrais + {info['augmentes']} augmentés + "
              f"{info['synthetiques']} synthétiques ; {len(splits)} plis (validation = vrais caractères seuls)")
        for kind in FEATURE_KINDS:
            F, F_te = extract_features(Xa, kind), extract_features(X_te, kind)
            for clf_name in CLASSIFIERS:
                t0 = time.time()
                gs = GridSearchCV(build_pipeline(clf_name), PARAM_GRIDS[clf_name], cv=splits, scoring="accuracy",
                                  n_jobs=-1, error_score=np.nan)
                gs.fit(F, ya)
                pred = gs.predict(F_te)
                i = gs.best_index_
                res = {
                    "variante": config, "classifieur": CLF_LABELS[clf_name], "features": FEATURE_LABELS[kind],
                    "clf": clf_name, "kind": kind, "dimensions": int(F.shape[1]),
                    "cv_accuracy": round(float(gs.best_score_), 4),
                    "cv_std": round(float(gs.cv_results_["std_test_score"][i]), 4),
                    "test_accuracy": round(float(accuracy_score(y_te, pred)), 4) if te.any() else None,
                    "best_params": {p.replace("clf__", ""): v for p, v in gs.best_params_.items()},
                    "duree_s": round(time.time() - t0, 1),
                }
                results.append(res)
                fitted[(config, clf_name, kind)] = (gs.best_estimator_, pred)
                print(f"  {res['classifieur']:4s} + {res['features']:12s} : CV {res['cv_accuracy']:.3f} "
                      f"(± {res['cv_std']:.3f}) | test {res['test_accuracy']} | {res['best_params']} | {res['duree_s']} s")

    best = max(results, key=lambda r: r["cv_accuracy"])
    model, pred = fitted[(best["variante"], best["clf"], best["kind"])]
    prefix = OUTPUTS_DIR / f"classifier_{source}"
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    write_tables(results, best, infos, prefix, tag)
    pairs = confused_pairs(y_te, pred)
    Path(f"{prefix}_confused_pairs.json").write_text(json.dumps(pairs, indent=2, ensure_ascii=False), encoding="utf-8")
    title = f"{best['classifieur']} + {best['features']} ({AUGMENT_LABELS[best['variante']]})"
    plot_confusion(y_te, pred, Path(f"{prefix}_confusion.png"), title, tag)
    plot_errors(X_te, y_te, pred, data["crops"][te], pairs, Path(f"{prefix}_errors.png"), tag)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    model_path = MODELS_DIR / ("char_classifier.joblib" if source == "annotations" else f"char_classifier_{source}.joblib")
    joblib.dump({"model": model, "features": best["kind"], "size": int(data["X"].shape[1]),
                 "hog_params": hog_params(int(data["X"].shape[1])), "classes": [str(c) for c in model.classes_],
                 "augment": best["variante"], "training_set": infos[best["variante"]],
                 "cv_accuracy": best["cv_accuracy"], "test_accuracy": best["test_accuracy"],
                 "best_params": best["best_params"], "dataset": f"dataset_{source}.npz", "source": source,
                 "avertissement": tag}, model_path)
    print(f"[best] {title} (choisi sur la validation croisée) -> {model_path}")
    print(f"[test] accuracy {best['test_accuracy']} ; paires les plus confondues :",
          [f"{p['vrai']}->{p['predit']} ({p['n']})" for p in pairs[:8]])
    return {"results": results, "best": best, "model": str(model_path)}


def write_tables(results: list[dict], best: dict, infos: dict, prefix: Path, tag: str) -> None:
    Path(f"{prefix}_results.json").write_text(json.dumps(
        {"avertissement": tag, "results": results, "best": best, "donnees_entrainement": infos},
        indent=2, ensure_ascii=False), encoding="utf-8")
    head = [f"> **{tag}**", ""] if tag else []
    lines = head + [f"### Les 4 combinaisons (variante retenue : {AUGMENT_LABELS[best['variante']]})", "",
                    "| Classifieur | Features | Dimensions | Accuracy CV (± écart-type) | Accuracy test | Meilleurs hyperparamètres |",
                    "|---|---|---|---|---|---|"]
    for r in results:
        if r["variante"] != best["variante"]:
            continue
        star = " **(meilleur en CV)**" if r is best else ""
        lines.append(f"| {r['classifieur']} | {r['features']} | {r['dimensions']} | {r['cv_accuracy']:.3f} "
                     f"(± {r['cv_std']:.3f}){star} | {r['test_accuracy']} | {r['best_params']} |")
    if len(infos) > 1:
        lines += ["", "### Comparaison des variantes de données d'entraînement (choix sur la validation croisée)", "",
                  "| Variante | Exemples d'apprentissage | Meilleure accuracy CV | Accuracy test correspondante |",
                  "|---|---|---|---|"]
        for config, info in infos.items():
            rs = [r for r in results if r["variante"] == config]
            b = max(rs, key=lambda r: r["cv_accuracy"])
            n = info["vrais"] + info["augmentes"] + info["synthetiques"]
            lines.append(f"| {AUGMENT_LABELS[config]} | {n} | {b['cv_accuracy']:.3f} ({b['classifieur']} + "
                         f"{b['features']}) | {b['test_accuracy']} |")
    Path(f"{prefix}_results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def confused_pairs(y_true: np.ndarray, y_pred: np.ndarray) -> list[dict]:
    c = Counter((t, p) for t, p in zip(y_true, y_pred) if t != p)
    return [{"vrai": t, "predit": p, "n": n} for (t, p), n in c.most_common()]


def plot_confusion(y_true: np.ndarray, y_pred: np.ndarray, out: Path, title: str, tag: str = "") -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    labels = sorted(set(y_true) | set(y_pred), key=lambda s: (s.isalpha(), s))
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    blues = LinearSegmentedColormap.from_list("seq", ["#ffffff", "#cce3fd", "#84b9f3", "#257de0", "#0e3d7e"])
    n = len(labels)
    fig, ax = plt.subplots(figsize=(max(5, 0.32 * n + 2), max(4.5, 0.32 * n + 1.8)))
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
    ax.set_title(f"Matrice de confusion (test) — {title}\nhors diagonale = erreurs" + (f"\n{tag}" if tag else ""),
                 loc="left", fontsize=10)
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    plt.close(fig)


def plot_errors(X: np.ndarray, y_true: np.ndarray, y_pred: np.ndarray, crops: np.ndarray, pairs: list[dict],
                out: Path, tag: str = "", n_pairs: int = 10, per_pair: int = 6) -> None:
    """Une ligne par paire confondue (les plus fréquentes) : exemples d'erreurs avec leur plaque."""
    import cv2
    rows = pairs[:n_pairs]
    if not rows:
        return
    s, scale, label_w, top = X.shape[1], 3, 140, 30 if tag else 0
    cell = s * scale + 26
    sheet = np.full((top + len(rows) * cell, label_w + per_pair * (s * scale + 70)), 255, np.uint8)
    if tag:
        cv2.putText(sheet, tag.replace("—", "-"), (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, 0, 2)
    for r, p in enumerate(rows):
        y0 = top + r * cell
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
    p.add_argument("--source", choices=list(SOURCES), default="annotations")
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--augment", choices=["auto", *AUGMENT_CONFIGS], default="auto",
                   help="auto = compare les 3 variantes et garde la meilleure en validation croisée.")
    a = p.parse_args(argv)
    run(a.source, a.folds, a.augment)
    return 0


if __name__ == "__main__":
    sys.exit(main())
