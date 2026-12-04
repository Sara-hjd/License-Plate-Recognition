# Explications pas à pas

Ce document explique chaque étape du projet en français simple : **ce qu'elle fait**, **pourquoi on la fait**, **les notions utilisées** (avec un exemple chiffré) et **comment lire les résultats**. Il est complété à chaque étape.

Rappel du pipeline :

```
photo de voiture ─► [1] prétraitement ─► [2a] YOLO trouve la plaque ─► plaque recadrée
                                                                          │
         "AB123CD" ◄─ [4] assemblage ◄─ [3] K-NN / SVM ◄─ [2b] découpage des caractères
```

---

## Étape 1 — Les données et leur préparation

### 1.1 Ce que contient le dataset

- 433 photos de voitures (`data/raw/images/Cars0.png` … `Cars432.png`).
- Pour chaque photo, un fichier XML (`data/raw/annotations/Cars0.xml`) au format **Pascal VOC**. Il donne la taille de l'image et la position de chaque plaque sous forme de **boîte englobante** : un rectangle décrit par son coin haut-gauche (`xmin`, `ymin`) et son coin bas-droit (`xmax`, `ymax`), en pixels.

Exemple réel, `Cars0.xml` : image de 500x268 px, plaque dans la boîte `xmin=226, ymin=125, xmax=419, ymax=173`. La plaque mesure donc 419 − 226 = **193 px de large** et 173 − 125 = **48 px de haut**.

Chiffres du dataset : 471 plaques au total (409 images avec 1 plaque, 18 avec 2, 5 avec 4, 1 avec 6), une seule classe (`licence`). 323 images ont un canal de transparence (alpha), que l'on supprime au chargement.

> ⚠️ Le dataset indique **où** sont les plaques, pas **ce qui est écrit dessus**. Il faudra créer nous-mêmes les labels des caractères (méthode semi-automatique, voir étape 3).

### 1.2 Redimensionnement en 320x320 (« letterbox »)

**Ce que ça fait.** Toutes les images sont mises à la même taille, 320x320 pixels.

**Pourquoi.**
- Un réseau de neurones travaille sur des images de taille fixe.
- 320 est petit, donc rapide sur CPU (le sujet impose CPU et `imgsz=320`).

**La notion : letterbox.** Les photos ne sont pas carrées : les étirer en 320x320 déformerait les plaques et les caractères. On **réduit l'image en gardant ses proportions**, puis on complète avec des **bandes grises** (valeur 114), comme les bandes noires d'un film sur une télé.

**Exemple chiffré (Cars0, 500x268) :**
1. Facteur d'échelle = min(320/500, 320/268) = min(0,64 ; 1,19) = **0,64**.
2. Nouvelle taille = 500 × 0,64 = 320 de large, 268 × 0,64 ≈ **172** de haut.
3. Il manque 320 − 172 = 148 px en hauteur : **74 px** de bande grise en haut et 74 en bas.

On mémorise ces paramètres (échelle 0,64, décalage vertical 74) pour chaque image dans `data/yolo/meta.json`. Ils permettent plus tard de **revenir à l'image d'origine** (étape 2b).

### 1.3 Ouverture et fermeture morphologiques

**Ce que ça fait.** Ce sont deux opérations de « nettoyage de forme » sur une image, avec un petit carré appelé **noyau** (par exemple 3x3 pixels) :

- **Érosion** : un pixel reste blanc seulement si *tout* son voisinage 3x3 est blanc. Les formes rétrécissent et les petits points blancs disparaissent.
- **Dilatation** : un pixel devient blanc si *au moins un* voisin est blanc. Les formes grossissent et les petits trous se bouchent.
- **Ouverture** = érosion puis dilatation : **supprime les petites taches blanches** (bruit) sans trop changer les grandes formes.
- **Fermeture** = dilatation puis érosion : **rebouche les petits trous noirs** et recolle les morceaux d'un caractère coupé.

**Exemple chiffré.** Un trait blanc de 1 pixel d'épaisseur (comme le « 1 » d'une petite plaque) :

```
avant          après érosion 3x3      après dilatation (= ouverture)
. . # . .      . . . . .              . . . . .
. . # . .      . . . . .              . . . . .
. . # . .  ─►  . . . . .         ─►   . . . . .
```

L'érosion 3x3 efface tout trait de moins de 3 px d'épaisseur, et la dilatation ne peut pas le faire revenir : **le trait a disparu**.

**Notre choix, et pourquoi.** Nous avons mesuré l'effet sur les 433 images en 320x320 :

| Noyau | Netteté de la zone plaque (médiane) | Commentaire |
|---|---|---|
| 1x1 (désactivé) | 100 % | image intacte |
| 3x3 | **32 %** | les traits des caractères sont effacés |
| 2x2 (pair) | 46 % | et l'image est **décalée de 2 px** : les boîtes ne tombent plus juste |

*Netteté = variance du Laplacien, une mesure de la quantité de contours fins dans la zone.*

À 320 px, une plaque ne fait que **20 px de haut** (médiane), donc un caractère en fait environ 12 et ses traits 1 à 2. Le noyau 3x3 détruit justement ce qui permet à YOLO de reconnaître une plaque. Nous avons donc décidé :
- **images 320x320 pour YOLO** : morphologie **désactivée** (noyau 1 = l'image ne change pas) ;
- **plaque recadrée en pleine résolution, après binarisation** (étape 2b) : ouverture + fermeture 3x3. Là, les caractères font 30 à 60 px de haut, et la morphologie sert vraiment à retirer les points parasites et à recoller les caractères coupés.

Le code refuse les noyaux pairs (2x2, 4x4) : leur centre tombe entre deux pixels, ce qui décale l'image.

### 1.4 Conversion des annotations au format YOLO

**Ce que ça fait.** YOLO ne lit pas les XML. Il attend, pour chaque image, un fichier `.txt` avec une ligne par objet :

```
classe  x_centre  y_centre  largeur  hauteur
```

Les 4 nombres sont **normalisés**, c'est-à-dire divisés par la taille de l'image : ils sont entre 0 et 1.

**Pourquoi.** C'est le format d'entraînement d'ultralytics. Normaliser rend les labels indépendants de la taille en pixels.

**Exemple chiffré (Cars0).** On applique à la boîte la *même* transformation qu'à l'image (× 0,64, puis + 74 en vertical) :
- x : 226 × 0,64 = 144,6 et 419 × 0,64 = 268,2 ;
- y : 125 × 0,642 + 74 = 154,2 et 173 × 0,642 + 74 = 185,0.

Puis on passe au format YOLO :
- x_centre = (144,6 + 268,2) / 2 / 320 = **0,645**
- y_centre = (154,2 + 185,0) / 2 / 320 = **0,530**
- largeur = (268,2 − 144,6) / 320 = **0,386**
- hauteur = (185,0 − 154,2) / 320 = **0,096**

Le fichier `data/yolo/labels/train/Cars0.txt` contient bien `0 0.645000 0.530084 0.386000 0.096269`.

### 1.5 Découpage entraînement / validation (80/20)

- **Train (346 images)** : les images sur lesquelles le modèle apprend.
- **Val (87 images)** : des images que le modèle **ne voit jamais pendant l'apprentissage**. On les garde pour mesurer honnêtement s'il sait généraliser. C'est comme un examen avec des exercices jamais vus.
- Le tirage est aléatoire mais **reproductible** grâce à une graine fixe (`seed=42`) : on obtient toujours le même découpage.

### 1.6 Comment lire les résultats de cette étape

- `python -m src.check_yolo_labels` affiche :
  - `écart max ... 0.000 px` : en refaisant le chemin inverse (label YOLO → image originale), on retombe exactement sur les boîtes du XML ;
  - `[OK] conversion cohérente`.
- `outputs/yolo_labels_check.png` : à gauche la photo d'origine avec la boîte du XML (vert), à droite l'image 320x320 avec la boîte lue dans le `.txt` YOLO (rouge). Les deux doivent entourer la même plaque.
- Ultralytics relit le dataset sans erreur : `346 images, 0 corrupt` et `87 images, 0 corrupt`.

---

## Étape 2a — Entraînement du détecteur YOLOv8-nano

### Ce que fait l'étape

On apprend à un réseau de neurones, **YOLOv8-nano**, à dessiner un rectangle autour de chaque plaque d'une image 320x320.

### Pourquoi YOLO, et pourquoi « nano »

- **YOLO** (*You Only Look Once*) analyse l'image **en une seule passe** et prédit directement des boîtes avec un **score de confiance** (entre 0 et 1). C'est rapide.
- **nano** est la plus petite version : 3,1 millions de paramètres, environ 5 ms par image sur notre CPU. C'est adapté à la contrainte « tout sur CPU ».

### Les notions

- **Apprentissage par transfert (fine-tuning).** On ne part pas de zéro : on part de poids `yolov8n.pt` déjà entraînés sur le dataset COCO (environ 118 000 images d'entraînement, 80 classes : voitures, personnes…). Le réseau sait déjà repérer bords, formes et textes. On l'**ajuste** à notre unique classe « plaque ». Avec seulement 346 images, c'est indispensable.
- **Epoch.** Un passage complet sur les 346 images d'entraînement. Avec un **batch** de 16 images, une epoch = 346 / 16 ≈ **22 mises à jour** des poids. Sur notre CPU, une epoch dure environ 7 s.
- **Loss (perte).** Un nombre qui mesure l'erreur du modèle sur ses prédictions. Il doit **baisser** au fil des epochs. YOLO en affiche trois :
  - `box_loss` : la boîte est-elle bien placée et de la bonne taille ?
  - `cls_loss` : le modèle est-il sûr que c'est une plaque, et pas du fond ?
  - `dfl_loss` : précision fine des bords de la boîte.
- **Augmentation de données.** À chaque epoch, ultralytics modifie aléatoirement les images d'entraînement : miroir, variations de couleur, **mosaïque** (4 images collées en une)… Le modèle voit ainsi plus de variété et apprend moins « par cœur ».
- **Surapprentissage (overfitting).** Le modèle devient excellent sur les images d'entraînement mais mauvais sur des images nouvelles : il a mémorisé au lieu de comprendre. On le détecte quand la loss de **validation** remonte alors que celle d'entraînement continue de baisser.
- **Arrêt anticipé (patience).** Après chaque epoch, on calcule un score sur val. Si ce score ne s'améliore pas pendant **20 epochs d'affilée** (`patience=20`), on arrête, et on garde les poids de la **meilleure** epoch (`best.pt`). Le maximum est fixé à 100 epochs.

### Les métriques d'évaluation, avec des mots simples

Pour savoir si une boîte prédite est « juste », on la compare à la vraie boîte avec l'**IoU**.

**IoU (Intersection over Union)** = surface commune aux deux boîtes / surface totale couverte par les deux.
- *Exemple* : deux boîtes de 100x40 px, décalées de 10 px horizontalement.
  - Intersection = 90 × 40 = 3 600.
  - Union = 4 000 + 4 000 − 3 600 = 4 400.
  - **IoU = 3 600 / 4 400 = 0,82**.
- IoU = 1 : boîtes identiques. IoU = 0 : aucun recouvrement. On considère souvent une détection **correcte si IoU ≥ 0,5**.

Ensuite, sur toutes les images de val :

- **Précision** = parmi les boîtes que le modèle propose, combien sont vraiment des plaques ?
  *« Quand il dit "plaque", a-t-il raison ? »* Une précision faible signifie beaucoup de **fausses alarmes** (faux positifs).
- **Rappel** = parmi les vraies plaques, combien le modèle en a-t-il trouvé ?
  *« Est-ce qu'il en oublie ? »* Un rappel faible signifie beaucoup de **plaques manquées** (faux négatifs).

*Exemple* : val contient **97 plaques**. Le modèle propose 100 boîtes, dont 90 correctes (IoU ≥ 0,5).
- Précision = 90 / 100 = **0,90** (10 fausses alarmes).
- Rappel = 90 / 97 = **0,93** (7 plaques oubliées).

Il y a un compromis. Si l'on baisse le seuil de confiance, le modèle propose plus de boîtes : le rappel monte, mais la précision baisse. La **courbe précision-rappel** montre ce compromis pour tous les seuils.

- **mAP50** = surface sous la courbe précision-rappel, avec une détection jugée correcte si **IoU ≥ 0,5**. Elle va de 0 à 1 : 1 signifie qu'on peut trouver toutes les plaques sans aucune fausse alarme. Elle répond à *« trouve-t-il les plaques ? »*.
- **mAP50-95** = même calcul refait pour 10 seuils d'IoU plus ou moins exigeants (0,50 ; 0,55 ; … ; 0,95), puis moyenné. Elle répond à *« les boîtes sont-elles **bien ajustées** au pixel près ? »*. Elle est toujours plus basse que la mAP50. Pour nous, elle compte : une boîte trop serrée coupe des caractères.

### Nos résultats (split val : 87 images, 97 plaques)

Entraînement : **88 epochs en 10 min** sur CPU (Apple M4 Pro). L'arrêt anticipé s'est déclenché parce que la meilleure epoch, la **68**, n'a pas été battue pendant 20 epochs.

| Métrique | Valeur | Ce que ça veut dire pour nous |
|---|---|---|
| Précision | **0,971** | Sur 100 boîtes proposées, environ 97 sont de vraies plaques : très peu de fausses alarmes. |
| Rappel | **0,887** | Sur 97 plaques, le modèle en trouve environ 86 : il en oublie environ 11. Ce sont surtout des plaques minuscules. |
| mAP50 | **0,913** | Le modèle trouve très bien les plaques (critère IoU ≥ 0,5). |
| mAP50-95 | **0,506** | Les boîtes sont correctes mais pas ajustées au pixel près. C'est pour ça qu'on ajoute une marge au recadrage (étape 2b). |

À titre de comparaison, après seulement 2 epochs on avait mAP50 = 0,54 et mAP50-95 = 0,25.

Image par image (`outputs/detector_val_per_image.json`), avec la règle « chaque plaque trouvée avec IoU ≥ 0,5 et aucune boîte en trop » : **80 images réussies sur 87**.

### Comment lire les résultats

**`runs/detect/plate/results.png` (courbes d'entraînement).**
- En haut, `train/*_loss` baissent régulièrement : le modèle apprend.
- En bas, `val/*_loss` baissent fortement jusqu'à l'epoch 40 environ, puis se stabilisent vers 1,5, alors que les pertes d'entraînement continuent de baisser. C'est le **début du surapprentissage** : le modèle progresse encore sur les images qu'il connaît, mais plus sur les nouvelles. L'arrêt anticipé intervient au bon moment.
- Les courbes `metrics/*` montent vite (epochs 1 à 15) puis plafonnent : mAP50 vers 0,9, mAP50-95 vers 0,5.
- Le pic de `val/cls_loss` vers l'epoch 7 est une instabilité fréquente en début d'entraînement, quand les poids bougent encore beaucoup. Il est sans conséquence : la courbe redescend aussitôt.

**`runs/detect/plate_val/` (courbes d'évaluation).**
- `PR_curve.png` : la courbe précision-rappel. Plus elle colle au coin haut-droit, mieux c'est. L'aire sous la courbe vaut la mAP50.
- `confusion_matrix.png` : plaques trouvées, plaques manquées (« background » prédit à la place d'une plaque) et fausses alarmes.

**`outputs/detector_val_success.png`.** Vert = vraie boîte, rouge = boîte prédite avec sa confiance. Sur les réussites, les deux rectangles se superposent (IoU 0,92 à 0,97).

**`outputs/detector_val_failures.png`.** Les échecs ont trois causes :
1. **Plaques minuscules** dans des scènes de rue (Cars121, Cars214, Cars277, Cars87). À 320 px, ces plaques font 4 à 8 px de haut, ce qui est presque invisible. C'est la limite principale du choix `imgsz=320`.
2. **Plaques non annotées.** Sur Cars121 et Cars89 (un collage de 5 voitures), le modèle détecte une **vraie** plaque que l'annotation n'a pas marquée. Elle est comptée comme fausse alarme alors que le modèle a raison. Les métriques sont donc légèrement pessimistes.
3. **Boîte trop large** (Cars396 : IoU 0,49, juste sous le seuil de 0,5). La plaque est trouvée mais la boîte déborde.

Pour la suite, ces échecs comptent peu : il y aura de toute façon peu de caractères lisibles sur une plaque de 5 px de haut.

---

## Étape 2b — Détection et recadrage de la plaque en pleine résolution

### Ce que fait l'étape

Pour une image, `src/detect_plate.py` :
1. donne l'image 320x320 à YOLO, qui renvoie des boîtes **dans le repère 320x320** ;
2. **ramène** ces boîtes dans le repère de la **photo d'origine** grâce aux paramètres du letterbox enregistrés dans `data/yolo/meta.json` ;
3. **élargit** chaque boîte d'une petite **marge** ;
4. **découpe** la plaque dans la photo d'origine et la sauvegarde (`data/plates/<split>/Cars10_0.png` : `_0` est la détection la plus sûre, `_1` la suivante…).

### Pourquoi

- **Pourquoi revenir à l'image d'origine ?** YOLO a besoin du 320x320, mais pour lire les caractères on veut le **maximum de pixels**. Sur Cars0, la plaque fait 193x48 px dans l'original contre seulement 124x31 px à 320.
- **Pourquoi une marge ?** La mAP50-95 de 0,51 montre que les boîtes ne sont pas parfaitement ajustées. Sans marge, on risque de couper le premier ou le dernier caractère. Un peu de fond en trop est sans danger : l'étape de segmentation filtrera les contours qui ne sont pas des caractères.

### La notion : la transformation inverse

À l'étape 1, on est passé de l'original au 320x320 par : `x_320 = x × échelle + décalage`.
Ici, on fait le chemin inverse : `x = (x_320 − décalage) / échelle`.

**Exemple chiffré (Cars0, échelle 0,64, décalage vertical 74 px).** YOLO prédit la boîte `(142,0 ; 154,3 ; 270,4 ; 183,2)` dans le 320x320 :
- x_min = (142,0 − 0) / 0,64 = **221,9**, et x_max = 270,4 / 0,64 = **422,5** ;
- y_min = (154,3 − 74) / 0,642 = **125,2**, et y_max = (183,2 − 74) / 0,642 = **170,1**.

La vraie boîte est `(226 ; 125 ; 419 ; 173)`, soit une IoU de **0,90**.

**La marge** vaut 25 % de la hauteur de la plaque, de chaque côté : 0,25 × (170,1 − 125,2) = 0,25 × 44,9 ≈ **11 px**. La zone découpée est donc `(210 ; 113 ; 434 ; 182)`, soit 224x69 px, et contient toute la plaque.

**Pourquoi 25 % ?** Nous avons mesuré, sur les plaques bien détectées du split val, la part de la vraie plaque contenue dans le recadrage :

| Marge (× hauteur) | Plaque entière dans le recadrage | Part moyenne de plaque couverte |
|---|---|---|
| 0,15 | 82 % des cas | 98,4 % |
| **0,25 (choisie)** | **93 %** | **99,5 %** |
| 0,35 | 96 % | 99,8 % |
| 0,50 | 100 % | 100 % |

0,25 est un bon compromis : presque toujours la plaque entière, sans trop de fond autour.

### Comment lire les résultats

- `python -m src.detect_plate --split val` affiche un résumé :
  - `images_with_detection: 86` sur 87 : une seule image sans aucune détection (Cars214, plaque minuscule) ;
  - `top1_mean_iou_original_frame: 0.768` : IoU moyenne de la détection la plus sûre, mesurée dans l'image d'origine ;
  - `top1_crop_contains_whole_plate_pct: 91.9` : dans 92 % des cas, la vraie plaque est entièrement dans le recadrage.
- Sur les 433 images (`--split all`) : 426 avec détection, 479 plaques recadrées, 96 % de plaques entières. Attention, ce chiffre est optimiste : le modèle a déjà vu les images de train.
- `data/plates/detections_<split>.json` : pour chaque recadrage, la boîte dans le 320x320, dans l'original, avec la marge, et l'IoU avec la vérité.
- `outputs/detect_plate_examples.png` : à gauche l'original (vert = vérité, rouge = zone découpée), à droite la plaque recadrée.
- **Vérification du passage par `meta.json`.** Un changement d'échelle + translation ne change pas l'IoU. On a vérifié que l'IoU calculée à 320 px et celle calculée dans l'original sont identiques, à l'arrondi près. Seule exception : Cars131, où la boîte prédite déborde dans la bande grise et est rognée au bord de l'image, ce qui est voulu.

### À retenir pour l'étape suivante (segmentation)

Les photos d'origine sont petites (souvent 400x300), donc les plaques recadrées le sont aussi : de 30 à 220 px de large, avec des caractères de 10 à 40 px de haut. Avant de binariser, il faudra **agrandir chaque plaque à une hauteur fixe** (par exemple 100 px). Sinon, même la morphologie 3x3 risque d'abîmer les caractères des plus petites plaques.
