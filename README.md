# License Plate Detection and Recognition (Image)

Projet universitaire de vision par ordinateur : à partir d'une image de voiture, **détecter la plaque d'immatriculation** puis **reconnaître sa chaîne alphanumérique**, avec un pipeline classique et léger qui tourne entièrement sur **CPU**.

- **Dataset** : [Car License Plate Detection](https://www.kaggle.com/datasets/andrewmvd/car-plate-detection) (Kaggle, `andrewmvd/car-plate-detection`) : 433 images PNG, annotations Pascal VOC (XML), une classe `licence`.
- **Contrainte** : CPU uniquement (YOLOv8-nano, `imgsz=320`).
- **Explications pas à pas** (notions, exemples chiffrés, lecture des résultats) : [docs/explications.md](docs/explications.md).
- **Où en est-on ?** [docs/resume_avancement.md](docs/resume_avancement.md) ; **pourquoi ces choix ?** [docs/journal_decisions.md](docs/journal_decisions.md).

> **Résultats actuels PROVISOIRES** (annotations non relues, segmentation version 2) : 93,9 % des caractères de test bien reconnus (SVM + HOG) ; sur la chaîne complète, 16 plaques de val sur 24 lues sans aucune erreur (67 %, 89,8 % des caractères), et 16 sur 20 quand le découpage est bon.

## Auteures

- **Sara Hajdaoui** ([@Sara-hjd](https://github.com/Sara-hjd))
- **Marwa Khabarate** ([@MARWAKHABARTE](https://github.com/MARWAKHABARTE))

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
| **1. Prétraitement** | Redimensionnement en 320x320 (letterbox par défaut, ou étirement). Ouverture puis fermeture morphologique (OpenCV), appliquées surtout à la plaque binarisée en pleine résolution, avant la segmentation | `src/preprocessing.py` |
| **2. Extraction de caractéristiques** | (a) Détection de la plaque avec **YOLOv8-nano** (ultralytics, CPU, `imgsz=320`). (b) Segmentation des caractères de la plaque recadrée par **contours OpenCV** : niveaux de gris, binarisation adaptative (comparée à Otsu), `findContours`, filtrage par ratio hauteur/largeur et par aire, puis (version 2) séparation des caractères collés et retrait des bandes / bords de cadre pris pour des « 1 », tri de gauche à droite | `src/convert_voc_to_yolo.py`, `src/train_detector.py`, `src/detect_plate.py`, `src/segment_chars.py` |
| **3. Apprentissage** | Classifieurs **K-NN** et **SVM** (scikit-learn, `GridSearchCV` + `GroupKFold`) comparés sur deux types de features : **pixels bruts** (20x20, proportions gardées) et **HOG** (skimage). Classes rares complétées par augmentation et caractères synthétiques (train uniquement) | `src/build_char_dataset.py`, `src/features.py`, `src/augment.py`, `src/train_classifier.py` |
| **4. Inférence** | Image → chaîne alphanumérique complète de la plaque, correction lettre/chiffre selon le format (Inde, Royaume-Uni), évaluation sur les photos de val | `src/recognize.py`, `src/run_all.py` |

## Arborescence

```
.
├── data/
│   ├── raw/          images/ + annotations/ Kaggle         (ignoré par git)
│   ├── yolo/         images/{train,val} labels/{train,val} data.yaml meta.json (ignoré)
│   ├── plates/       plaques recadrées en pleine résolution (ignoré)
│   └── chars/        segmented/<plaque>/NN.png + segmentation.json, dataset_<source>.npz (ignoré)
├── annotations/      versionné : image_groups.csv (copies), plates_reference_sample.csv (43 plaques lues),
│                     plates_proposals.csv (289 propositions à vérifier),
│                     plates_sara.csv / plates_marwa.csv (annotations), plates_annotations.csv (fusion),
│                     plates_provisional.csv (annotations PROVISOIRES, générées)
├── docs/             explications.md (chaque étape), journal_decisions.md, resume_avancement.md, images/
├── models/           yolov8n_plate.pt versionné ; autres poids et .joblib ignorés
├── notebooks/        exploration et démonstration
├── outputs/          figures de contrôle, prédictions       (ignoré)
├── src/
│   ├── paths.py               chemins centraux
│   ├── download_dataset.py    téléchargement et organisation de data/raw
│   ├── preprocessing.py       resize 320x320 + ouverture/fermeture
│   ├── duplicates.py          détection des images en double (groupes)
│   ├── convert_voc_to_yolo.py VOC -> YOLO, split 80/20 par groupe, data.yaml
│   ├── check_yolo_labels.py   vérification visuelle et numérique des labels
│   ├── train_detector.py      YOLOv8n (CPU)
│   ├── detect_plate.py        détection + recadrage pleine résolution
│   ├── segment_chars.py       segmentation des caractères (contours)
│   ├── annotate.py            outil d'annotation semi-automatique (Streamlit)
│   ├── merge_annotations.py   fusion des annotations de Sara et Marwa
│   ├── build_char_dataset.py  annotations -> caractères 20x20 étiquetés, split train/test par groupe
│   ├── provisional_annotations.py  annotations provisoires (propositions sans hésitation)
│   ├── features.py            normalisation 20x20, pixels bruts + HOG
│   ├── augment.py             augmentation + caractères synthétiques (classes rares)
│   ├── train_classifier.py    K-NN + SVM, GridSearchCV + GroupKFold, matrice de confusion
│   ├── recognize.py           pipeline complet image -> texte, évaluation, démo
│   └── run_all.py             refait les étapes 3 et 4 en une commande
├── requirements.txt
└── README.md
```

## Installation

Python 3.10 à 3.12 recommandé.

```bash
git clone https://github.com/Sara-hjd/License-Plate-Recognition.git
cd License-Plate-Recognition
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

# 2. Prétraitement + conversion VOC -> YOLO (320x320, letterbox, split 80/20 par groupe de copies, seed 42)
python -m src.convert_voc_to_yolo
#    options : --resize-mode stretch | --morph-kernel 3 (noyau impair ; 1 = désactivé, défaut) | --val-ratio 0.2 | --seed 42

# 3. Vérification de la conversion (figure dans outputs/yolo_labels_check.png)
python -m src.check_yolo_labels --n 3

# (optionnel) aperçu du prétraitement seul
python -m src.preprocessing --input data/raw/images --output outputs/preprocessed --limit 10

# 4. Détecteur YOLOv8n : le modèle entraîné models/yolov8n_plate.pt est fourni dans le dépôt,
#    il n'est donc PAS nécessaire de réentraîner. Pour vérifier ses performances sur val
#    (+ galeries outputs/detector_val_{success,failures}.png) :
python -m src.train_detector --eval-only
#    Pour réentraîner (100 epochs max, arrêt anticipé si 20 epochs sans progrès, ~10 min sur CPU) :
#    python -m src.train_detector       (écrase models/yolov8n_plate.pt)

# 5. Détection + recadrage des plaques en pleine résolution (data/plates/<split>/)
python -m src.detect_plate --split val
python -m src.detect_plate --image chemin/vers/voiture.png

# 6. Segmentation des caractères (plaque agrandie à 200 px, seuillage adaptatif,
#    ouverture/fermeture 3x3, contours filtrés) -> data/chars/segmented/
python -m src.detect_plate --split all     # recadre les plaques des 433 images
python -m src.segment_chars                # + histogramme et galeries dans outputs/
python -m src.segment_chars --compare      # comparaison Otsu / adaptatif sur la référence
python -m src.segment_chars --plate data/plates/all/Cars0_0.png   # figure étape par étape
python -m src.segment_chars --ablation     # mesure chaque amélioration de la segmentation (version 2)
```

## Annotation des caractères (semi-automatique)

Prérequis : étapes 1 à 6 ci-dessus (`data/plates/all/` doit exister).

```bash
python -m src.annotate --annotateur sara     # ou : --annotateur marwa
```

Le navigateur s'ouvre sur http://localhost:8501 (même commande sur Mac et Windows ; `Ctrl+C` dans le terminal pour arrêter).
Pour chaque plaque, tapez son texte puis `Entrée`. Si le nombre de lettres correspond aux caractères découpés, vérifiez chaque paire (caractère, lettre) puis cliquez sur **Valider**. Suivez les [règles d'annotation](#règles-dannotation) ci-dessous.

- Chacune a sa moitié des plaques et son fichier `annotations/plates_<annotateur>.csv`, sauvegardé après chaque plaque. L'outil reprend là où on s'est arrêtée.
- Une seule copie par groupe d'images identiques est proposée : le texte est recopié sur les autres copies à la fusion.
- **Toutes les plaques sont pré-remplies** avec le statut « à vérifier » : les 43 plaques de la référence et 289 propositions de lecture (`annotations/plates_proposals.csv` : texte proposé, statut proposé comme « illisible » ou « fantaisie », hésitations O/0, I/1, B/8, S/5). Rien n'est validé tant que vous n'avez pas cliqué ; une plaque déjà traitée n'est jamais écrasée.
- Commencez par le filtre **« Hésitations »** (barre latérale) : les plaques dont un caractère est ambigu.
- Filtre **« Segmentation améliorée »** : plaques déjà validées avec un mauvais découpage que la segmentation version 2 découpe au bon nombre de caractères ; revalidez-les pour qu'elles servent à l'apprentissage.
- La version de la segmentation affichée est enregistrée avec chaque plaque (colonne `segmentation`, vide = version 1) : le dataset redécoupe chaque plaque avec **sa** version, donc rien de ce qui est déjà annoté n'est perdu après une mise à jour du code.
- Pour partager le travail, commitez votre fichier `annotations/plates_<annotateur>.csv`, puis fusionnez les deux :

```bash
python -m src.merge_annotations             # -> annotations/plates_annotations.csv
```

### Règles d'annotation

À appliquer de la même façon par les deux annotatrices.

1. **Texte : uniquement des lettres et des chiffres, en majuscules, sans espaces, tirets ni points.** On tape le numéro d'immatriculation dans l'ordre de lecture (ligne du haut puis ligne du bas, de gauche à droite), sans les mentions décoratives (nom de l'État, du pays, du garage). L'outil fait la conversion tout seul au moment où l'on appuie sur `Entrée` : `ab-12 cd` devient `AB12CD`.
2. **O/0, I/1, B/8, S/5 : se fier à la forme et au format du pays.** Exemples de formats :
   - Inde : 2 lettres (État) + 2 chiffres (district) + 1 à 3 lettres + 4 chiffres, par ex. `KL01CA2555` ;
   - Royaume-Uni : 2 lettres + 2 chiffres + 3 lettres, par ex. `PU18BES`.

   Ainsi, dans `KL01CA2555`, les 3e et 4e positions forment le numéro du district : ce sont **toujours des chiffres**, mais pas forcément `0` (par ex. `KL10…`, `KL45…`). Un rond à ces positions est donc un `0`, jamais un `O`, et un trait vertical est un `1`, jamais un `I`. **Si la forme et le format ne suffisent pas à trancher, marquer la plaque « Illisible ».**
3. **Refuser la plaque si un caractère est mal découpé, même si le compte est juste.** Exemples : deux lettres collées dans une même case, une lettre coupée en deux, un morceau de décor pris pour un caractère. Il suffit de décocher la case de ce caractère : **toute la plaque** est alors exclue de l'apprentissage. Son texte est gardé pour l'évaluation finale. Si c'est la lettre tapée qui est fausse (et non le découpage), corriger le texte au lieu de décocher.
4. **Relire toutes les plaques « à vérifier »** (filtre « À vérifier » dans la barre latérale). Ce sont les 43 plaques de la référence, pré-remplies : elles ne sont pas prises en compte tant qu'on ne les a pas validées (ou marquées autrement).

### Choix de conception

- **Pas de morphologie sur les images 320x320 de YOLO** : à cette taille, une plaque fait ~20 px de haut. Une ouverture/fermeture 3x3 efface les traits des caractères (netteté de la zone plaque divisée par 3). La morphologie est donc appliquée à la plaque binarisée en pleine résolution, avant la segmentation. Les noyaux pairs sont interdits car ils décalent l'image.
- **Letterbox plutôt qu'étirement** : redimensionner en 320x320 sans conserver le ratio déforme les caractères, ce qui fausserait le filtrage par ratio hauteur/largeur de la segmentation. Le mode `stretch` reste disponible pour comparer.
- **Boîtes et images transformées ensemble** : les boîtes VOC subissent la même transformation (échelle + padding) que l'image, puis sont normalisées par 320. `data/yolo/meta.json` conserve les paramètres de chaque image pour faire l'opération inverse.
- **Recadrage de la plaque en pleine résolution** : à l'inférence, la boîte prédite à 320x320 est ramenée dans le repère de l'image originale (`inverse_transform_boxes`). Les caractères sont segmentés sur ce recadrage, plus net qu'un recadrage à 320 px.
- **Même prétraitement à l'entraînement et à l'inférence** : `preprocess_image` est la seule fonction utilisée dans les deux cas.

## Phase 3 : classifieur de caractères

Le dataset Kaggle annote **uniquement la position des plaques, pas leur texte**. Les caractères étiquetés viennent donc de nos annotations : quand la segmentation trouve exactement `len(texte)` caractères (et qu'aucune case n'est décochée), le i-ème caractère reçoit la i-ème lettre.

```bash
python -m src.build_char_dataset    # fusion des annotations -> data/chars/dataset_annotations.npz
                                    # (caractères 20x20, split train/test par groupe de photos,
                                    #  répartition des 36 classes -> outputs/char_dataset_annotations_*)
python -m src.train_classifier      # K-NN / SVM x pixels bruts / HOG, GridSearchCV + GroupKFold (5 plis)
                                    # -> outputs/classifier_annotations_* + models/char_classifier.joblib
python -m src.features --figure     # figure explicative de HOG -> docs/images/hog_example.png
python -m src.augment               # figure de l'augmentation -> docs/images/augmentation_example.png
```

- Le test (`val` du détecteur) contient des photos que ni YOLO ni le classifieur n'ont vues ; tous les caractères d'une photo et de ses copies sont du même côté.
- Le meilleur modèle est choisi sur la validation croisée, **pas** sur le test.
- En attendant l'annotation : `--source provisional` (propositions de lecture sans hésitation, **résultats PROVISOIRES**). Pour tester le code seul : `--source reference` (43 plaques ; scores non significatifs).
- Classes rares (< 10 exemples d'entraînement) et absentes (Q) : augmentation jusqu'à 40 exemples par classe + 20 caractères synthétiques par classe (polices proches des plaques), **sur le train uniquement** ; le test et les plis de validation ne contiennent que de vrais caractères. `--augment auto` (défaut) compare « aucune », « augmentation » et « augmentation + synthétiques » en validation croisée.

## Phase 4 : de la photo au texte

```bash
python -m src.recognize --image data/raw/images/Cars111.png    # démo : affiche la photo avec la boîte et le texte
                                                               # (--no-show : enregistre seulement dans outputs/)
python -m src.recognize --evaluate --source provisional        # évaluation sur les photos de val
python -m src.run_all --source provisional                     # étapes 3 + 4 d'un coup (provisoire)
python -m src.run_all --source annotations                     # idem, quand l'annotation sera finie
```

- Correction lettre/chiffre selon le format de la plaque (Inde, Royaume-Uni), seulement vers un « sosie » (8↔B, 0↔O…) ; désactivable avec `--no-correction`.
- Mesures : précision par caractère, % de plaques entièrement correctes, distance d'édition moyenne ; cause de chaque échec (détection, segmentation ou classification) ; galeries dans `outputs/recognize_<source>_{successes,failures}.png`.

## État d'avancement

- [x] Structure du projet, dépendances, `.gitignore`
- [x] Téléchargement et organisation du dataset
- [x] Phase 1 : prétraitement (resize 320x320 + ouverture/fermeture)
- [x] Conversion VOC → YOLO + split 80/20 + `data.yaml` + vérification
- [x] Phase 2a : entraînement et évaluation YOLOv8n, détection et recadrage des plaques
- [x] Phase 2b : segmentation des caractères (72 % des plaques de référence avec le bon nombre de caractères, 86 % à ±1)
- [x] Segmentation version 2 : bandes / bords de cadre écartés, caractères collés séparés (86 % de la référence exacte ; échecs de segmentation de la chaîne : 8 → 4)
- [x] Split train/val par groupe de copies (136 images en double) et réentraînement de YOLO (mAP50 = 0,91 sur 60 photos uniques)
- [x] Outil d'annotation semi-automatique + fusion
- [ ] Annotation des plaques (Sara + Marwa)
- [x] Pré-remplissage de toutes les plaques (propositions « à vérifier »)
- [x] Phase 3 : code du dataset de caractères, features (pixels bruts / HOG), K-NN / SVM (testé sur la référence)
- [x] Annotations provisoires + classes rares (augmentation, synthétiques) + entraînement provisoire (SVM : 93,9 % des caractères de test)
- [x] Phase 4 : pipeline de bout en bout, correction par format, évaluation, démo, `run_all` (provisoire : 67 % de plaques exactes)
- [ ] Relancer `python -m src.run_all --source annotations` sur les annotations validées et mettre à jour les résultats
- [ ] (optionnel) « M » étroit lu « H », « M » coupé en deux, plaques sur deux lignes
