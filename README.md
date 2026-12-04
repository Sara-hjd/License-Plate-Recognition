# License Plate Detection and Recognition (Image)

Projet universitaire de vision par ordinateur : à partir d'une image de voiture, **détecter la plaque d'immatriculation** puis **reconnaître sa chaîne alphanumérique**, avec un pipeline classique et léger qui tourne entièrement sur **CPU**.

- **Dataset** : [Car License Plate Detection](https://www.kaggle.com/datasets/andrewmvd/car-plate-detection) (Kaggle, `andrewmvd/car-plate-detection`) : 433 images PNG, annotations Pascal VOC (XML), une classe `licence`.
- **Contrainte** : CPU uniquement (YOLOv8-nano, `imgsz=320`).

## Pipeline

```
image ─► [1] prétraitement ─► [2a] YOLOv8n ─► plaque ─► [2b] segmentation ─► caractères
            320x320 +              (CPU)        recadrée     (contours OpenCV)
            ouverture/fermeture                                     │
                                                                    ▼
             "AB123CD" ◄─ [4] inférence ◄─ [3] K-NN / SVM ◄─ features (pixels bruts | HOG)
```

| Phase | Contenu | Fichiers |
|---|---|---|
| **1. Prétraitement** | Redimensionnement en 320x320 (letterbox par défaut, ou étirement) et ouverture puis fermeture morphologique (OpenCV) | `src/preprocessing.py` |
| **2. Extraction de caractéristiques** | (a) Détection de la plaque avec **YOLOv8-nano** (ultralytics, CPU, `imgsz=320`). (b) Segmentation des caractères de la plaque recadrée par **contours OpenCV** : niveaux de gris, binarisation Otsu ou adaptative, `findContours`, filtrage par ratio hauteur/largeur et par aire, tri de gauche à droite | `src/convert_voc_to_yolo.py`, `src/train_detector.py`, `src/detect_plate.py`, `src/segment_chars.py` |
| **3. Apprentissage** | Classifieurs **K-NN** et **SVM** (scikit-learn, `GridSearchCV`) comparés sur deux types de features : **pixels bruts** (20x20 ou 28x28, normalisés) et **HOG** (skimage) | `src/features.py`, `src/train_classifier.py` |
| **4. Inférence** | Image → chaîne alphanumérique complète de la plaque | `src/recognize.py` |

## Arborescence

```
.
├── data/
│   ├── raw/          images/ + annotations/ Kaggle         (ignoré par git)
│   ├── yolo/         images/{train,val} labels/{train,val} data.yaml meta.json (ignoré)
│   └── chars/        caractères segmentés + labels         (ignoré)
├── models/           poids YOLO, modèles .joblib            (ignoré)
├── notebooks/        exploration et démonstration
├── outputs/          figures de contrôle, prédictions       (ignoré)
├── src/
│   ├── paths.py               chemins centraux
│   ├── download_dataset.py    téléchargement et organisation de data/raw
│   ├── preprocessing.py       resize 320x320 + ouverture/fermeture
│   ├── convert_voc_to_yolo.py VOC -> YOLO, split 80/20, data.yaml
│   ├── check_yolo_labels.py   vérification visuelle et numérique des labels
│   ├── train_detector.py      YOLOv8n (CPU)
│   ├── detect_plate.py
│   ├── segment_chars.py
│   ├── features.py            pixels bruts + HOG
│   ├── train_classifier.py    KNN + SVM, GridSearchCV
│   └── recognize.py           pipeline complet image -> texte
├── requirements.txt
└── README.md
```

## Installation

Python 3.10 à 3.12 recommandé.

```bash
python3.11 -m venv .venv
source .venv/bin/activate          # Windows : .venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
```

> Sur une machine sans GPU, `pip` installe une version de PyTorch qui fonctionne sur CPU (macOS ARM : wheel standard). Sous Linux, pour éviter le téléchargement de CUDA :
> `pip install torch --index-url https://download.pytorch.org/whl/cpu` avant `pip install -r requirements.txt`.

## Téléchargement du dataset

### Option A — API Kaggle (recommandée)

1. Sur kaggle.com : *Settings → API → Create New Token*, ce qui télécharge `kaggle.json`.
2. Placer le fichier :
   ```bash
   mkdir -p ~/.kaggle && mv ~/Downloads/kaggle.json ~/.kaggle/ && chmod 600 ~/.kaggle/kaggle.json
   ```
   (ou définir les variables d'environnement `KAGGLE_USERNAME` et `KAGGLE_KEY`).
3. Lancer :
   ```bash
   python -m src.download_dataset
   ```

Équivalent en ligne de commande : `kaggle datasets download -d andrewmvd/car-plate-detection -p data/raw --unzip`.

### Option B — sans identifiants

Le dataset est public. Si aucun identifiant Kaggle n'est trouvé, `python -m src.download_dataset` télécharge l'archive publique de façon anonyme. On peut aussi passer une archive téléchargée à la main :

```bash
python -m src.download_dataset --zip ~/Downloads/archive.zip
```

Le script range les fichiers dans `data/raw/images/` et `data/raw/annotations/`, puis vérifie qu'il y a bien 433 paires image/XML.

## Utilisation (étapes déjà implémentées)

```bash
# 1. Données
python -m src.download_dataset

# 2. Prétraitement + conversion VOC -> YOLO (320x320, letterbox, ouverture/fermeture 3x3, split 80/20, seed 42)
python -m src.convert_voc_to_yolo
#    options : --resize-mode stretch | --morph-kernel 0 (désactive) | --val-ratio 0.2 | --seed 42

# 3. Vérification de la conversion (figure dans outputs/yolo_labels_check.png)
python -m src.check_yolo_labels --n 3

# (optionnel) aperçu du prétraitement seul
python -m src.preprocessing --input data/raw/images --output outputs/preprocessed --limit 10
```

### Choix de conception

- **Letterbox plutôt qu'étirement** : redimensionner en 320x320 sans conserver le ratio déforme les caractères, ce qui fausserait le filtrage par ratio hauteur/largeur de la segmentation. Le mode `stretch` reste disponible pour comparer.
- **Boîtes et images transformées ensemble** : les boîtes VOC subissent la même transformation (échelle + padding) que l'image, puis sont normalisées par 320. `data/yolo/meta.json` conserve les paramètres de chaque image pour faire l'opération inverse.
- **Recadrage de la plaque en pleine résolution** : à l'inférence, la boîte prédite à 320x320 est ramenée dans le repère de l'image originale (`inverse_transform_boxes`). Les caractères sont segmentés sur ce recadrage, plus net qu'un recadrage à 320 px.
- **Même prétraitement à l'entraînement et à l'inférence** : `preprocess_image` est la seule fonction utilisée dans les deux cas.

## Labels des caractères (phase 3)

Le dataset Kaggle annote **uniquement la position des plaques, pas leur texte ni leurs caractères**. Pour entraîner K-NN et SVM, il faut donc construire `data/chars/`. Deux pistes :

1. **Annotation semi-automatique (recommandée)** : saisir le texte de chaque plaque une fois (par ex. `data/chars/plates.csv` : `image,texte`). Quand la segmentation trouve exactement `len(texte)` caractères, chaque caractère reçoit automatiquement son label, dans l'ordre de gauche à droite. Les plaques mal segmentées sont écartées ou corrigées à la main.
2. **Données complémentaires** : caractères synthétiques (rendus avec des polices de plaques et augmentés) ou un dataset de caractères existant, pour compléter les classes rares.

Format cible : `data/chars/<label>/<image>_<index>.png` ou `data/chars/labels.csv`.

## État d'avancement

- [x] Structure du projet, dépendances, `.gitignore`
- [x] Téléchargement et organisation du dataset
- [x] Phase 1 : prétraitement (resize 320x320 + ouverture/fermeture)
- [x] Conversion VOC → YOLO + split 80/20 + `data.yaml` + vérification
- [ ] Phase 2a : entraînement et inférence YOLOv8n
- [ ] Phase 2b : segmentation des caractères
- [ ] Phase 3 : labels des caractères, features (pixels bruts / HOG), K-NN / SVM
- [ ] Phase 4 : pipeline de reconnaissance de bout en bout
