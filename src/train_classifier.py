"""Phase 3b — Entraînement et comparaison des classifieurs de caractères : K-NN et SVM.

Entrée  : data/chars/ (images de caractères + labels, voir README « Labels des caractères »)
Sortie  : models/<clf>_<features>.joblib (Pipeline scikit-learn : StandardScaler + classifieur)
          + tableau comparatif (accuracy, F1 macro) et matrices de confusion dans outputs/

Plan d'expériences : {KNN, SVM} x {pixels bruts, HOG}, avec GridSearchCV (validation croisée
stratifiée) sur le train et évaluation sur un test mis de côté.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from src.paths import CHARS_DIR, MODELS_DIR

PARAM_GRIDS = {
    "knn": {"clf__n_neighbors": [1, 3, 5, 7], "clf__weights": ["uniform", "distance"]},
    "svm": {"clf__C": [0.1, 1, 10, 100], "clf__kernel": ["linear", "rbf"], "clf__gamma": ["scale", 0.01, 0.001]},
}


def load_char_dataset(chars_dir: Path = CHARS_DIR) -> tuple[list[np.ndarray], np.ndarray]:
    """Charge les images de caractères et leurs labels.

    TODO : lire data/chars/labels.csv (fichier, label) ou la structure data/chars/<label>/*.png.
    """
    raise NotImplementedError


def build_pipeline(clf_name: str):
    """Pipeline(StandardScaler, KNeighborsClassifier | SVC).

    TODO
    """
    raise NotImplementedError


def run_experiments(test_size: float = 0.2, seed: int = 42, cv: int = 5) -> dict:
    """Lance les 4 combinaisons, retourne et sauvegarde les résultats.

    TODO : train_test_split stratifié, GridSearchCV(scoring="f1_macro", n_jobs=-1),
           classification_report, confusion_matrix, joblib.dump(best_estimator_, MODELS_DIR / ...).
    """
    raise NotImplementedError


if __name__ == "__main__":
    raise SystemExit("TODO: train_classifier non implémenté")
