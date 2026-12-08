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

- **Train (345 images)** : les images sur lesquelles le modèle apprend.
- **Val (88 images)** : des images que le modèle **ne voit jamais pendant l'apprentissage**. On les garde pour mesurer honnêtement s'il sait généraliser. C'est comme un examen avec des exercices jamais vus.
- Le tirage est aléatoire mais **reproductible** grâce à une graine fixe (`seed=42`) : on obtient toujours le même découpage.
- Le tirage se fait **par groupe d'images identiques** : toutes les copies d'une même photo vont du même côté. Le premier découpage, image par image, provoquait une fuite de données (voir la section « Fuite de données » plus bas).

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

### Nos résultats (nouveau découpage par groupes : val = 88 images, 60 photos différentes, 97 plaques)

Entraînement : **88 epochs en 10 min** sur CPU (Apple M4 Pro). L'arrêt anticipé s'est déclenché parce que la meilleure epoch, la **68**, n'a pas été battue pendant 20 epochs.

| Métrique | Val complet (88 images) | Une copie par photo (60 images) | Ce que ça veut dire pour nous |
|---|---|---|---|
| Précision | **0,945** | 0,935 | Sur 100 boîtes proposées, environ 94 sont de vraies plaques : peu de fausses alarmes. |
| Rappel | **0,876** | 0,837 | Le modèle trouve 84 à 88 % des plaques. Celles qu'il oublie sont surtout minuscules. |
| mAP50 | **0,933** | 0,908 | Le modèle trouve très bien les plaques (critère IoU ≥ 0,5). |
| mAP50-95 | **0,543** | 0,483 | Les boîtes sont correctes mais pas ajustées au pixel près. C'est pour ça qu'on ajoute une marge au recadrage (étape 2b). |

La colonne « une copie par photo » est la plus honnête : dans le val complet, une photo présente en 3 exemplaires compte 3 fois.

À titre de comparaison, après seulement 2 epochs on avait mAP50 = 0,54 et mAP50-95 = 0,25. Les résultats du premier découpage (avec fuite) sont dans la section « Fuite de données ».

Image par image (`outputs/detector_val_per_image.json`), avec la règle « chaque plaque trouvée avec IoU ≥ 0,5 et aucune boîte en trop » : **77 images réussies sur 88**.

### Comment lire les résultats

**`runs/detect/plate/results.png` (courbes d'entraînement).**
- En haut, `train/*_loss` baissent régulièrement : le modèle apprend.
- En bas, `val/box_loss` baisse jusqu'à l'epoch 60-70 environ (de 1,61 à 1,34), puis se stabilise, alors que la perte d'entraînement continue de baisser (1,19 → 1,09). C'est le **début du surapprentissage** : le modèle progresse encore sur les images qu'il connaît, mais plus sur les nouvelles. L'arrêt anticipé intervient au bon moment.
- Les courbes `metrics/*` montent vite (epochs 1 à 20) puis plafonnent : mAP50 vers 0,9, mAP50-95 vers 0,5.
- `val/cls_loss` est très haute à l'epoch 1 (5,0) : au départ, le modèle ne sait pas encore ce qu'est une « plaque ». Elle chute dès les epochs suivantes.

**`runs/detect/plate_val/` (courbes d'évaluation).**
- `PR_curve.png` : la courbe précision-rappel. Plus elle colle au coin haut-droit, mieux c'est. L'aire sous la courbe vaut la mAP50.
- `confusion_matrix.png` : plaques trouvées, plaques manquées (« background » prédit à la place d'une plaque) et fausses alarmes.

**`outputs/detector_val_success.png`.** Vert = vraie boîte, rouge = boîte prédite avec sa confiance. Sur les réussites, les deux rectangles se superposent (IoU 0,92 à 0,97).

**`outputs/detector_val_failures.png`.** Les 11 échecs ont quatre causes :
1. **Plaques minuscules** dans des scènes de rue (Cars121, Cars139, Cars214, Cars229). À 320 px, ces plaques font 4 à 8 px de haut, ce qui est presque invisible. C'est la limite principale du choix `imgsz=320`.
2. **Collages de plusieurs photos** (Cars106 : 4 voitures, plaques petites ou de biais).
3. **Plaques non annotées.** Sur Cars214, le modèle détecte une **vraie** plaque d'une autre voiture que l'annotation n'a pas marquée. Elle est comptée comme fausse alarme alors que le modèle a raison. Les métriques sont donc légèrement pessimistes.
4. **Plaque inhabituelle** (Cars384 : « DX 103 » sur le côté d'une voiture) ou **boîte mal ajustée** (Cars132 : IoU 0,48, juste sous le seuil de 0,5).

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
- **Pourquoi une marge ?** La mAP50-95 d'environ 0,5 montre que les boîtes ne sont pas parfaitement ajustées. Sans marge, on risque de couper le premier ou le dernier caractère. Un peu de fond en trop est sans danger : l'étape de segmentation filtrera les contours qui ne sont pas des caractères.

### La notion : la transformation inverse

À l'étape 1, on est passé de l'original au 320x320 par : `x_320 = x × échelle + décalage`.
Ici, on fait le chemin inverse : `x = (x_320 − décalage) / échelle`.

**Exemple chiffré (Cars0, échelle 0,64, décalage vertical 74 px).** YOLO prédit la boîte `(145,2 ; 155,8 ; 269,9 ; 183,9)` dans le 320x320 :
- x_min = (145,2 − 0) / 0,64 = **226,9**, et x_max = 269,9 / 0,64 = **421,7** ;
- y_min = (155,8 − 74) / 0,642 = **127,4**, et y_max = (183,9 − 74) / 0,642 = **171,2**.

La vraie boîte est `(226 ; 125 ; 419 ; 173)`, soit une IoU de **0,90**.

**La marge** vaut 25 % de la hauteur de la plaque, de chaque côté : 0,25 × (171,2 − 127,4) = 0,25 × 43,8 ≈ **11 px**. La zone découpée est donc `(215 ; 116 ; 433 ; 183)`, soit 218x67 px, et contient toute la plaque.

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
  - `images_with_detection: 84` sur 88 : 4 images sans aucune détection (plaques minuscules) ;
  - `top1_mean_iou_original_frame: 0.782` : IoU moyenne de la détection la plus sûre, mesurée dans l'image d'origine ;
  - `top1_crop_contains_whole_plate_pct: 90.5` : dans 90 % des cas, la vraie plaque est entièrement dans le recadrage.
- Sur les 433 images (`--split all`) : 423 avec détection, 477 plaques recadrées, 94 % de plaques entières. Attention, ce chiffre est optimiste : le modèle a déjà vu les images de train.
- `data/plates/detections_<split>.json` : pour chaque recadrage, la boîte dans le 320x320, dans l'original, avec la marge, et l'IoU avec la vérité.
- `outputs/detect_plate_examples.png` : à gauche l'original (vert = vérité, rouge = zone découpée), à droite la plaque recadrée.
- **Vérification du passage par `meta.json`.** Un changement d'échelle + translation ne change pas l'IoU. On a vérifié que l'IoU calculée à 320 px et celle calculée dans l'original sont identiques, à l'arrondi près. Seule exception : Cars131, où la boîte prédite déborde dans la bande grise et est rognée au bord de l'image, ce qui est voulu.

### À retenir pour l'étape suivante (segmentation)

Les photos d'origine sont petites (souvent 400x300), donc les plaques recadrées le sont aussi : de 30 à 220 px de large, avec des caractères de 10 à 40 px de haut. Avant de binariser, il faudra **agrandir chaque plaque à une hauteur fixe** (par exemple 100 px). Sinon, même la morphologie 3x3 risque d'abîmer les caractères des plus petites plaques.

---

## Étape 2c — Segmentation des caractères

### Ce que fait l'étape

Pour chaque plaque recadrée (`data/plates/all/`, 477 plaques), `src/segment_chars.py` isole chaque caractère et le sauvegarde en noir et blanc dans `data/chars/segmented/<plaque>/00.png, 01.png…`, dans l'ordre de lecture. Ces petites images serviront à entraîner K-NN et SVM (étape 3).

```
plaque ─► agrandie à 200 px ─► gris ─► binaire (caractères en blanc) ─► ouverture/fermeture
       ─► contours ─► filtrage (garder ce qui ressemble à un caractère) ─► tri ─► caractères
```

### Avant de commencer : quels types de plaques contient le dataset ?

Nous avons regardé un échantillon aléatoire de **60 plaques** (graine fixe) :

| Origine | Part | Exemples | Format typique |
|---|---|---|---|
| Inde | ~37 % | KL01CA2555, MH12BG7237 | 2 lettres (État) + 2 chiffres + 1-2 lettres + 4 chiffres = **9-10 caractères** |
| Royaume-Uni | ~18 % | G526JHD, OX65AWD (jaune à l'arrière) | 2 lettres + 2 chiffres + 3 lettres = **7 caractères** |
| États-Unis / Canada | ~12 % | YNTZDBG (Virginie), HNYCHIL3 (New York) | plaques « personnalisées », 5 à 8 caractères |
| Autres pays d'Europe | ~5 % | 26-SPF-4 (Pays-Bas), AB44887 (Danemark) | 6-7 caractères |
| Autres pays d'Asie | ~3 % | SDN7484U (Singapour), une plaque en **écriture thaï** | — |
| Fantaisie / inconnu | ~12 % | BATMAN, KWID (plaque de concession) | variable |
| Illisible (flou, minuscule) | ~13 % | — | — |

**Ce que ça change pour nous :**
- L'alphabet à reconnaître : **26 lettres latines + 10 chiffres = 36 classes**. Les plaques thaïes sont trop rares pour être apprises, on les écartera.
- L'histogramme du nombre de caractères trouvés (plus bas) a deux pics, à **7** et à **10**. Ce sont exactement les formats britannique et indien.
- Certaines paires se ressemblent beaucoup selon la police : **O/0, I/1, B/8, S/5, Z/2, G/6**. Le format peut aider (sur une plaque indienne, les positions 3-4 sont toujours des chiffres).
- Certaines lettres (Q, X, Z…) seront rares : peu d'exemples pour les apprendre.
- Il existe des **plaques sur 2 lignes** (environ 7 % de l'échantillon, souvent indiennes), et des plaques **claires sur fond sombre** (noires, rouges, vertes : environ 14 %).

### 1. Agrandir la plaque à une hauteur fixe : 200 px

**Pourquoi une hauteur fixe ?** Les plaques recadrées vont de 11 à 300 px de haut (44 px en médiane). Les seuils de filtrage (« un caractère fait au moins 15 % de la hauteur ») et la taille du noyau morphologique n'ont de sens que si toutes les plaques sont à la même échelle. On garde les proportions : seule la hauteur est fixée.

**Pourquoi 200 et pas 100 ?** Nous avons mesuré. Le noyau morphologique imposé fait **3x3 pixels**, une taille fixe. À 100 px de haut, l'espace entre deux caractères ne fait parfois que 1 à 2 px : la **fermeture 3x3 colle les caractères voisins** (« 5514 » devient une seule tache), et l'**ouverture efface les traits fins**. À 200 px, ces espaces font 4 à 10 px, et le 3x3 devient un petit nettoyage sans danger.

| Hauteur (adaptatif, bloc = ¼ de la hauteur, C = 10, ouverture/fermeture 3x3) | Plaques avec le bon nombre de caractères | Sans morphologie |
|---|---|---|
| 100 px | 54 % | 74 % |
| 150 px | 70 % | 72 % |
| **200 px** | **72 %** | 77 % |

Sans morphologie, la hauteur change peu (72 à 77 %). C'est bien le noyau 3x3, trop gros pour les petites plaques, qui fait chuter le score à 100 px.

*Exemple chiffré : Cars0 est recadrée en 218x67 px, puis agrandie ×3,0 → 651x200 px.*

L'agrandissement n'ajoute pas de détails réels : il « étire » les pixels existants (interpolation bicubique). Il sert seulement à ce que le noyau 3x3 soit petit par rapport aux caractères.

### 2. Niveaux de gris

On passe de 3 valeurs par pixel (bleu, vert, rouge) à une seule : la **luminosité**, de 0 (noir) à 255 (blanc). La couleur ne sert pas à lire un caractère, seul le contraste compte.

### 3. Binarisation : Otsu ou seuillage adaptatif ?

**Binariser** = décider, pour chaque pixel, s'il appartient à un caractère (blanc, 255) ou au fond (noir, 0). Il faut choisir un **seuil**.

**Otsu (seuil global).** Otsu regarde l'histogramme de tous les niveaux de gris de l'image. Il cherche le seuil qui sépare le mieux deux groupes, les pixels sombres et les pixels clairs, en rendant chaque groupe le plus homogène possible. Il donne **un seul seuil pour toute l'image**.
- *Exemple (Cars0)* : Otsu choisit le seuil **85**.
- Problème : à cause d'une ombre, le fond de la plaque vaut **89** à gauche et **117** à droite. 89 n'est qu'à 4 niveaux du seuil : avec un peu de bruit, une partie du fond de gauche bascule du côté des caractères.

**Seuillage adaptatif (seuil local).** Pour chaque pixel, on calcule la **moyenne de ses voisins** dans un carré de 51x51 px (pondérée, les voisins proches comptent plus). Le pixel est un caractère s'il est plus sombre que cette moyenne locale moins C = 10. Chaque zone a donc **son propre seuil**, ce qui gère naturellement les ombres et les reflets.
- *Exemple (Cars0)* :
  - un pixel du « K » vaut **17**, la moyenne autour de lui **38,2**, donc le seuil est 38,2 − 10 = 28,2. Comme 17 < 28,2, c'est un **caractère** (blanc) ;
  - un pixel du fond vaut **117**, la moyenne autour **98,3**, donc le seuil est 88,3. Comme 117 > 88,3, c'est du **fond** (noir).
- **Taille du bloc (51)** : environ ¼ de la hauteur de la plaque. Il doit être plus grand qu'un trait de caractère, sinon l'intérieur d'un trait épais est comparé à lui-même et devient « fond ».
- **C (10)** : la marge demandée. Avec un C trop petit, le moindre grain de bruit devient blanc ; avec un C trop grand, les caractères pâles disparaissent.

**Comment on a choisi : avec des mesures.** Le dataset ne dit pas combien de caractères contient chaque plaque. Nous avons donc **lu à la main 43 plaques** tirées au hasard (`annotations/plates_reference_sample.csv` : texte, nombre de caractères, polarité, pays ; les doublons et les plaques illisibles sont exclus). Pour chaque réglage, on compte les plaques où la segmentation trouve **exactement** le bon nombre de caractères. 66 réglages ont été testés (`python -m src.segment_chars --compare`) :

| Méthode (200 px, ouverture/fermeture 3x3) | Nombre exact | À ±1 près | Erreur moyenne | Polarité correcte |
|---|---|---|---|---|
| Otsu (meilleur réglage) | 58 % | 67 % | 1,9 caractère | 93 % |
| **Adaptatif, bloc 51, C = 10 (retenu)** | **72 %** | **86 %** | **0,6 caractère** | **100 %** |

L'adaptatif l'emporte nettement. Otsu « rate » en moyenne 1,9 caractère par plaque : sur les plaques avec ombre ou reflet, des caractères entiers se fondent dans le fond.

> Limite de la mesure : 43 plaques, c'est peu. Une différence d'une seule plaque fait varier le score de 2,3 points. Seuls les écarts nets (comme 72 % contre 58 %) sont fiables. Certains réglages voisins font 2 plaques de mieux : nous ne changeons pas les paramètres pour si peu, sinon on « apprendrait par cœur » ces 43 plaques.

### 4. Caractères clairs ou sombres : la polarité

Les caractères doivent **toujours finir en blanc**, car c'est ce que `findContours` cherche. Or certaines plaques ont des caractères sombres sur fond clair (environ 86 %), d'autres l'inverse (plaques noires, rouges ou vertes).

**Notre méthode : essayer les deux et garder celle qui donne le plus de caractères plausibles.**
- Hypothèse « caractères sombres » : on binarise l'image telle quelle.
- Hypothèse « caractères clairs » : on binarise l'image **inversée** (255 − gris), où les caractères clairs deviennent sombres.

*Exemple (Cars0)* : l'hypothèse « sombres » donne **10** caractères plausibles, l'hypothèse « claires » seulement **2**. On garde « sombres ».

Sur les 43 plaques de référence, la polarité est juste **dans 100 % des cas**, y compris pour PEN 15 (blanc sur noir) et MH 01 DB 0001 (blanc sur vert). Sur les 477 plaques : 383 « sombres sur clair » et 94 « claires sur sombre ».

### 5. Ouverture et fermeture 3x3 sur l'image binaire

Rappel (étape 1.3) : l'**ouverture** supprime les petites taches blanches, et la **fermeture** rebouche les petits trous et les petites coupures dans les caractères.

*Avant/après sur Cars0* (`outputs/segmentation_steps_Cars0_0.png`) :

| Image | Nombre de taches blanches |
|---|---|
| Binaire brute | 49 |
| Après ouverture 3x3 | 32 (17 grains de bruit supprimés) |
| Après fermeture 3x3 | 31 (morceaux recollés) |

**Mesure honnête :** à 200 px, la morphologie ne change presque pas le nombre de caractères trouvés (72 % avec, 77 % sans, soit 2 plaques d'écart sur 43). Elle produit des caractères plus propres. À 100 px, elle était **nuisible** (54 % contre 74 %). C'est pour ça que la hauteur de 200 px et le noyau 3x3 vont ensemble.

### 6. Contours et filtrage

**Contour** = la ligne qui fait le tour d'une tache blanche. `cv2.findContours` les trouve tous.

**Mode `RETR_CCOMP`.** Souvent, le **cadre** de la plaque forme une grande tache blanche qui entoure les caractères. Le mode le plus simple (`RETR_EXTERNAL`) ne garderait que les contours les plus extérieurs : le cadre, sans les caractères ! `RETR_CCOMP` donne le contour extérieur de **chaque** tache, même si elle est à l'intérieur d'une autre, et range à part les contours des trous (l'intérieur d'un « 0 » ou d'un « 8 »), que l'on ignore.

Pour chaque contour, on calcule sa **boîte englobante** (x, y, largeur w, hauteur h), puis on applique des règles :

| Règle | Seuil | Ce qu'elle élimine |
|---|---|---|
| Hauteur / hauteur de la plaque | entre 0,15 et 0,80 | grains, vis, petits textes (trop petits) ; cadre (trop grand) |
| Largeur / hauteur | entre 0,08 et 1,2 | cadre, bandes, tirets, caractères collés (trop larges) |
| Aire de la boîte / aire de la plaque | entre 0,2 % et 15 % | très grandes taches |
| Touche le bord de l'image | interdit | morceaux de carrosserie, bord du cadre coupé |
| Hauteur proche des autres caractères | ±30 % de la hauteur médiane | logos, petits textes isolés de bonne taille |

*Exemple chiffré (Cars0, plaque de 651x200 px) : 31 contours, dont 10 gardés.*
- Le **« K »** : boîte de 44x88 px. Hauteur 88/200 = **0,44** ✓, largeur/hauteur 44/88 = **0,50** ✓, aire 44×88/(651×200) = **3,0 %** ✓. **Gardé.**
- Le **cadre** : boîte de 621x174 px. Hauteur 174/200 = **0,87** > 0,80 ✗. **Rejeté.**
- Un **grain** de 6x6 px : hauteur 6/200 = **0,03** < 0,15 ✗. **Rejeté.**
- Au total : 19 contours trop petits, 1 trop grand, 1 mauvais ratio, et **10 caractères gardés**.

*Sur les 477 plaques*, les rejets se répartissent ainsi : 9 119 trop petits, 571 touchant le bord, 304 mauvais ratio, 214 hauteurs incohérentes, 115 trop grands, 18 aire. La règle d'aire ne sert presque jamais : les règles de hauteur et de ratio font déjà le travail.

**Ce qu'on a essayé et abandonné :** découper les taches trop larges (caractères collés) à l'endroit où il y a le moins de pixels blancs en colonne (« projection verticale »). Mesuré sur la référence : **pas de gain** (67 % contre 70 %), car on découpait aussi des taches qui n'étaient pas des caractères. On a gardé le code simple.

### 7. Tri dans l'ordre de lecture

On trie les caractères par **x** croissant, de gauche à droite. Pour les plaques sur **2 lignes**, on regroupe d'abord les caractères par ligne, puis on lit la ligne du haut avant celle du bas.

**Règle pour décider que deux caractères sont sur la même ligne :** leurs boîtes se **chevauchent verticalement** d'au moins la moitié de la hauteur du plus petit. Exemple : un « 7 » qui va de y = 60 à y = 120 et un « 6 » qui va de y = 50 à y = 105 se chevauchent de 60 à 105, soit 45 px. Le plus petit fait 55 px de haut, la moitié vaut 27,5 px, et 45 ≥ 27,5 : ils sont sur la même ligne. Les lignes se construisent **de proche en proche** : si A est sur la même ligne que B, et B sur la même que C, alors A, B et C forment une seule ligne, même si A et C ne se chevauchent plus.

**Pourquoi cette règle (corrigée pendant le test de l'outil d'annotation).** La première version comparait la **hauteur du centre** de chaque caractère à celle de la ligne : si l'écart dépassait 0,6 × la hauteur d'un caractère, le caractère commençait une nouvelle ligne. Sur une plaque **photographiée de biais**, les caractères descendent en escalier : sur Cars10 (« 2765 »), le « 2 » était tellement plus bas que le « 5 » qu'il était rangé seul sur une « 2e ligne ». L'ordre lu devenait alors 7, 6, 5, 2. Avec le chevauchement de proche en proche, chaque caractère touche son voisin, et la ligne suit la pente.

Mesure sur les 477 plaques : l'ordre change pour **11 plaques**. Sur ces 11 plaques :
- **7 plaques inclinées sont corrigées** (Cars10, Cars247, Cars126, Cars97, Cars15, Cars258, Cars380) ;
- 2 plaques gardent leurs vrais caractères dans le même ordre ; seule une barre parasite passe de la fin au début (Cars313, Cars94) ;
- 2 plaques étaient illisibles et le restent (Cars302, Cars89).

Résultat sur la référence : le bon nombre de lignes pour **41 plaques sur 43**, contre 40 avec l'ancienne règle.

### Comment lire les résultats

**Distribution du nombre de caractères** (`outputs/segmentation_count_hist.png`, 477 plaques) :
- **79 %** des plaques ont entre 4 et 10 caractères, avec les deux pics à 7 (UK) et 10 (Inde) ;
- **21 %** en ont moins de 4. Ce sont surtout les petites plaques : leur recadrage fait 34 px de haut en médiane (contre 47 px pour les autres), et 43 % font moins de 30 px. Une plaque de 20 px de haut agrandie à 200 px reste floue ;
- 10 plaques (2 %) n'ont aucun caractère trouvé, et 4 en ont plus de 10 (bruit).

**Sur la référence (43 plaques)** : 31 avec exactement le bon nombre (72 %), 37 à ±1 près (86 %). *(Version 1. Après les améliorations de l'étape 2e, c'est 37 sur 43, soit 86 %.)* Avec les recadrages du premier détecteur, c'était 33 (77 %) : la segmentation est sensible au cadrage exact de la plaque.

**`outputs/segmentation_success.png`** : pour chaque plaque, l'image avec les boîtes, l'image binaire et les caractères extraits dans l'ordre.

> ⚠️ « Bon nombre » ne veut pas dire « chaque caractère parfait ». Sur BYHM136, le compte est juste (7) mais le « M » est coupé en deux morceaux, et un morceau de « H » compense. L'outil d'annotation devra donc **montrer chaque caractère** à côté de son label pour validation.

**`outputs/segmentation_failures.png`** : les 12 échecs de la référence ont trois causes.

| Cause | Plaques | Ce qui se passe |
|---|---|---|
| **Bord ou bande de pays pris pour un caractère** | Cars34, Cars197, Cars321, Cars324, Cars386 | Une fine bande verticale (bord rouge, bande bleue « GB »/« DK », bords du cadre) ressemble à un « I » ou un « 1 ». Il y a **1 ou 2 caractères en trop**. |
| **Plaque sur 2 lignes de tailles différentes** | Cars46, Cars63, Cars99 | « MH14 / GN » en petit à côté de « 9239 » en grand : la règle « hauteur proche des autres » rejette l'une des deux tailles. |
| **Caractères cassés ou collés** (flou, basse résolution) | Cars41, Cars148, Cars233, Cars249 | Une lettre floue se coupe en deux (le « M » de MH01BB550), ou deux caractères se touchent (« UP » sur UP16TC1366, « 42 » sur KA42N0852). |

**Pour la suite (annotation semi-automatique)** : on ne donnera un label automatique que si le nombre de caractères trouvés est **égal** à la longueur du texte saisi. D'après la référence, ce sera le cas d'environ 7 plaques lisibles sur 10. Les autres seront corrigées à la main ou ignorées.

---

## Correction : fuite de données et nouveau découpage train/val

### Ce qu'est une fuite de données, en mots simples

Le jeu de validation sert d'**examen** : on vérifie que le modèle sait reconnaître des plaques sur des images qu'il n'a **jamais vues**. Si une image de l'examen se trouve aussi dans les exercices d'entraînement, le modèle « connaît déjà la réponse » : il peut la réciter au lieu de la trouver. Sa note est alors **trop belle**, et on surestime ce qu'il fera sur de nouvelles photos. C'est une **fuite de données** (*data leakage*) : de l'information du test a « fui » dans l'entraînement.

### Ce que nous avons trouvé

En étudiant les plaques, nous avons remarqué des images identiques (Cars0 et Cars147 par exemple). Résultat : sur 433 images, il n'y a que **297 photos différentes**. **136 images sont des copies**, réparties en 86 groupes (jusqu'à 5 exemplaires de la même photo).

Le premier découpage tirait les images une par une. Des copies se sont donc retrouvées des deux côtés : **36 images de val sur 87 avaient une jumelle dans train**.

### Comment on repère les copies (`src/duplicates.py`)

1. **Empreinte exacte (hash md5 des pixels).** On transforme tous les pixels de l'image en une « signature » de 32 caractères. Deux images aux pixels identiques ont la même signature, et la moindre différence d'un seul pixel la change complètement. Cette méthode trouve 134 copies.
2. **Empreinte perceptuelle (dHash).** Certaines copies ont été réenregistrées avec d'infimes différences de pixels : Cars219, Cars243 et Cars424 sont la même photo, mais leurs signatures exactes diffèrent. On réduit alors l'image à 17x16 pixels en gris, puis on note pour chaque pixel s'il est plus clair que son voisin de droite. Cela donne 256 bits (oui/non). Deux images de même taille qui diffèrent sur **au plus 10 bits sur 256** sont considérées comme des copies. Cela ajoute 2 groupes, soit 136 copies au total.

Le résultat est sauvegardé dans `annotations/image_groups.csv` (image, groupe, split). Chaque groupe porte le nom de sa première image, par exemple `Cars147 → groupe Cars0`.

### Le nouveau découpage

On mélange les **groupes** (et non plus les images) avec la graine 42, puis on remplit val groupe par groupe jusqu'à 20 % des images : **345 images en train, 88 en val** (60 photos différentes). `python -m src.check_yolo_labels` vérifie maintenant qu'**aucun groupe n'est à cheval** sur train et val : `groupes de copies à cheval sur train et val : 0`.

### Comparaison des résultats du détecteur

| Évaluation | Images val | Précision | Rappel | mAP50 | mAP50-95 |
|---|---|---|---|---|---|
| Ancien découpage, val complet (**avec fuite**) | 87 | 0,971 | 0,887 | 0,913 | 0,506 |
| Ancien découpage, seulement les images sans jumelle | 51 | 0,950 | 0,833 | 0,863 | 0,434 |
| **Nouveau découpage**, val complet | 88 | 0,945 | 0,876 | 0,933 | 0,543 |
| **Nouveau découpage**, une copie par photo | 60 | 0,935 | 0,837 | 0,908 | 0,483 |

**Comment lire ce tableau :**
- **La fuite gonflait les chiffres.** Dans l'ancien découpage, les 36 images « déjà vues » obtenaient un score parfait (mAP50 = 1,000). Les images vraiment nouvelles faisaient nettement moins bien (0,863).
- **Le nouveau chiffre honnête est la dernière ligne** : mAP50 = **0,91**, mAP50-95 = **0,48**, mesurés sur 60 photos jamais vues, chacune comptée une fois.
- **Ces scores se comparent avec prudence.** Ce ne sont pas les mêmes images de validation d'une ligne à l'autre, et avec 50 à 60 images, une seule plaque ratée fait varier la mAP de 1 à 2 points. L'important n'est pas l'écart exact : c'est que le nouveau chiffre est **fiable**.

### Pour l'étape 3

Les caractères d'une même image (et de ses copies) devront rester **ensemble**, tous en entraînement ou tous en test. Sinon, la même fuite se reproduirait pour K-NN et SVM : un « 7 » découpé dans Cars0 et le même « 7 » découpé dans Cars147 sont exactement la même image. On utilisera pour cela la colonne `group` de `annotations/image_groups.csv`.

---

## Étape 2d — Annotation semi-automatique des plaques

### Ce que fait l'étape

Pour entraîner K-NN et SVM (étape 3), il faut des **exemples étiquetés** : des images de caractères avec la lettre qu'elles représentent (« cette image est un K »). Le dataset Kaggle ne les fournit pas : il donne seulement la position des plaques. On les fabrique donc nous-mêmes, avec un outil qui fait le travail répétitif à notre place.

Le principe tient en une phrase : **on tape le texte de la plaque une seule fois, et l'outil donne à chaque caractère découpé sa lettre.** Si la segmentation a trouvé 10 caractères et qu'on tape « KL01CA2555 » (10 lettres), alors le caractère n° 0 reçoit « K », le n° 1 reçoit « L », etc. On vérifie d'un coup d'œil chaque paire (image, lettre) : si un caractère est mal découpé, on décoche sa case, et toute la plaque est écartée de l'apprentissage.

Gain de temps : taper 7 lettres et vérifier 7 paires prend environ 10 secondes par plaque, contre 7 étiquettes à saisir une par une.

### Pourquoi une page web locale (Streamlit)

Il fallait un outil qui marche **pareil sur Mac et sur Windows**, sans rien installer de compliqué. Streamlit est une bibliothèque Python : on écrit l'interface en Python, et elle s'affiche dans le navigateur. Rien ne part sur Internet : la page tourne **sur notre propre ordinateur**, à l'adresse `http://localhost:8501` (« localhost » veut dire « cet ordinateur-ci »).

On a écarté tkinter (la bibliothèque d'interface intégrée à Python) : elle n'est pas toujours installée, par exemple avec le Python de Homebrew sur Mac.

### Comment le lancer

Depuis le dossier du projet, avec l'environnement virtuel activé :

```bash
# Mac
source .venv/bin/activate
python -m src.annotate --annotateur sara

# Windows
.venv\Scripts\activate
python -m src.annotate --annotateur marwa
```

Le navigateur s'ouvre tout seul sur la page d'annotation. Pour **arrêter**, on revient dans le terminal et on tape `Ctrl+C`. On peut fermer et relancer quand on veut : rien n'est perdu (voir « Sauvegarde et reprise »).

Prérequis (une seule fois) : `pip install -r requirements.txt`, puis `python -m src.convert_voc_to_yolo` et `python -m src.detect_plate --split all`, qui créent les plaques recadrées dans `data/plates/all/`.

### Ce qu'on voit à l'écran

![Plaque pré-remplie « à vérifier »](images/annotation/annot_01_cars0_a_verifier.png)

De haut en bas :
1. **Le titre** : nom de la plaque, position (1 / 159) et statut. Juste dessous, les **copies identiques** de cette photo (voir plus bas).
2. **La plaque** avec les caractères trouvés encadrés en rouge et numérotés de 0 à 9 dans l'ordre de lecture ; à droite, **l'image binaire** (caractères en blanc), pour comprendre ce que la segmentation a « vu ».
3. **Les caractères découpés**, un par case, numérotés.
4. **La zone de texte** où l'on tape le texte de la plaque, puis `Entrée`. Au moment où l'on appuie sur `Entrée`, l'outil **réécrit le champ** : il met tout en majuscules et retire les espaces, tirets et points. « ab-12 cd » devient « AB12CD ». C'est ce texte nettoyé qui est comparé au nombre de caractères découpés : on voit donc exactement ce qui sera enregistré.
5. **Les paires (caractère, lettre)**, avec une case cochée par paire. Elles n'apparaissent que si le nombre de lettres tapées est égal au nombre de caractères découpés.
6. **Les boutons d'action**.

### La règle des longueurs, avec des exemples

| Plaque | Segmentation | Texte tapé | Ce qui se passe |
|---|---|---|---|
| Cars8 | 7 caractères | G526JHD (7) | 7 paires affichées (capture ci-dessous). On vérifie, on valide : **7 caractères étiquetés**. |
| Cars6 | 7 caractères (dont l'oiseau du décor) | 802.11N → 80211N (6) | 6 ≠ 7 : un avertissement orange. Le texte est gardé, mais **aucun caractère** de cette plaque ne sert à l'apprentissage. |
| Cars0 | 10 caractères | KL01CA2555 (10) | 10 paires. Si le n° 2 est mal découpé, on le **décoche** : la plaque est validée (texte gardé), mais **aucun** de ses caractères ne sert à l'apprentissage. |

![Les paires caractère / lettre](images/annotation/annot_04_cars8_paires.png)

![Nombre différent : texte gardé, caractères non utilisés](images/annotation/annot_03_cars6_nombre_different.png)

**Pourquoi refuser plutôt que corriger quand les nombres ne correspondent pas ?** Si la segmentation a trouvé 7 morceaux pour 6 lettres, on ne sait pas quel morceau est en trop. Deviner, c'est risquer de donner la mauvaise lettre à une image, et un K-NN apprend ses erreurs aussi bien que le reste. Mieux vaut **moins d'exemples, mais justes**. Le texte de la plaque reste utile : à l'étape 4, il servira à mesurer si la chaîne complète lit correctement la plaque.

**Quand décocher une case ?** Quand le caractère est **mal découpé** : deux lettres collées, une lettre coupée en deux, un morceau de décor, ou un ordre faux qui fait que la lettre ne correspond plus à l'image. Si c'est seulement la lettre tapée qui est fausse, on **corrige le texte** au lieu de décocher.

**Pourquoi exclure toute la plaque pour un seul caractère ?** Quand le compte est juste mais qu'un caractère est mal découpé, c'est souvent que **deux erreurs se compensent**. Exemple : un « M » coupé en deux morceaux (+1) et un « 2 » collé au « 7 » (-1). On a bien 7 morceaux pour 7 lettres, mais à partir du « M », chaque morceau reçoit une lettre qui ne lui correspond pas. On ne peut pas savoir à l'œil quelles autres paires sont touchées : il est plus sûr d'écarter toute la plaque. Ses numéros de cases décochées restent notés dans la colonne `caracteres_refuses`, pour garder une trace.

### Les règles d'annotation

Comme nous sommes deux à annoter, il faut des **règles communes**. Sinon, l'une écrirait « KL-01 » et l'autre « KL01 », ou l'une lirait un « O » là où l'autre lit un « 0 », et K-NN apprendrait les deux à la fois. Les règles complètes sont dans le README (section « Règles d'annotation »). En résumé :
1. seulement des lettres et chiffres en majuscules, sans espaces, tirets ni points (l'outil s'en charge) ;
2. pour O/0, I/1, B/8, S/5 : se fier à la forme et au **format du pays**. En Inde, `KL01CA2555` = 2 lettres + 2 chiffres + lettres + 4 chiffres, donc les 3e et 4e positions (le numéro du district) sont **toujours des chiffres**, mais pas forcément `0` : `KL01`, `KL10`, `KL45`… Un rond à ces positions est un `0`, jamais un `O`. S'il reste un doute : « Illisible » ;
3. un caractère mal découpé, même si le compte est juste : on décoche sa case, et **toute la plaque** sort de l'apprentissage ;
4. relire toutes les plaques « à vérifier ».

**Pourquoi « Illisible » plutôt que deviner ?** Une étiquette fausse est pire qu'une étiquette manquante. Avec K-NN, un « O » étiqueté « 0 » dans la base d'entraînement fera répondre « 0 » à chaque fois qu'un « O » lui ressemblera.

### Les boutons et les statuts

| Bouton | Statut enregistré | La plaque sert-elle ? |
|---|---|---|
| ✅ Valider | `valide` | Oui : texte gardé, et caractères étiquetés si les nombres correspondent |
| ⏭️ Passer | `passe` | Pas encore : on y reviendra (filtre « Passées » à gauche) |
| 🌫️ Illisible | `illisible` | Non (plaque floue, trop petite, coupée) |
| 🎭 Fantaisie | `fantaisie` | Non (plaque personnalisée, par ex. « NBEYOND » : un mot choisi par le propriétaire, pas un format officiel) |
| 🔤 Hors latin | `hors_latin` | Non (alphabet arabe, cyrillique, etc. : nos classes sont A-Z et 0-9) |
| 🚫 Pas une plaque | `pas_une_plaque` | Non (le détecteur s'est trompé : phare, autocollant…) |
| ◀ Précédente / Suivante ▶ | (rien) | Navigation seule, rien n'est enregistré |

On a ajouté « Pas une plaque » aux options demandées : le détecteur fait parfois des fausses détections (voir 2a), et il faut pouvoir les écarter proprement.

**Pourquoi garder le texte des plaques « fantaisie » ?** Leurs caractères sont de vraies lettres latines, mais la plaque n'est pas représentative. On garde la trace pour pouvoir changer d'avis plus tard ; pour l'instant, elles sont exclues.

### Le partage du travail entre Sara et Marwa

- **Une seule copie par photo.** On a vu (section « fuite de données ») que certaines photos existent en 2 ou 3 exemplaires. Annoter Cars0 puis Cars147, qui est la même photo, serait du temps perdu. L'outil ne montre que **la première copie de chaque groupe** ; les autres recevront le même texte automatiquement à la fusion.
- **Une moitié chacune.** Les groupes sont distribués un sur deux : le 1er à Sara, le 2e à Marwa, le 3e à Sara… Résultat : **159 plaques pour Sara, 173 pour Marwa** (332 plaques en tout ; les 145 autres recadrages sont des copies). Les nombres ne sont pas exactement égaux, car certaines photos contiennent plusieurs plaques.
- **Un fichier chacune** : `annotations/plates_sara.csv` et `annotations/plates_marwa.csv`. Comme chacune modifie seulement son propre fichier, git ne verra **jamais de conflit** entre nos deux travaux.
- **Les 43 plaques déjà lues** (`annotations/plates_reference_sample.csv`) sont pré-remplies avec le statut **« à vérifier »** : 24 chez Sara, 19 chez Marwa. Leur texte est déjà tapé, mais il faut le relire : une plaque « à vérifier » n'est pas considérée comme terminée. Il suffit de vérifier les paires et de cliquer sur Valider.

### Le pré-remplissage de toutes les plaques (propositions de lecture)

Pour gagner du temps, **toutes les plaques** de nos deux listes ont été lues une première fois à l'œil, en plus des 43 plaques de référence. Les 289 propositions sont dans `annotations/plates_proposals.csv`, avec 6 colonnes :

| Colonne | Exemple | Sens |
|---|---|---|
| `crop` | Cars53_0.png | la plaque |
| `annotateur` | sara | dans quelle liste elle se trouve |
| `texte` | CH10OSE | le texte proposé (vide si la plaque est proposée illisible, hors latin ou « pas une plaque ») |
| `proposition` | fantaisie | le **statut proposé**, vide si c'est une plaque ordinaire |
| `doute` | O/0 I/1 | les paires de caractères qui se ressemblent et qu'il faut vérifier |
| `note` | format UK -> CH10… | l'explication (format du pays, taille de l'image, élément décoratif…) |

**Rien n'est validé automatiquement.** Au lancement, l'outil ajoute chaque proposition dans votre fichier avec le statut **« à vérifier »**, et seulement pour les plaques qui n'y sont pas encore : un travail déjà fait n'est jamais écrasé. C'est vous qui validez.

À l'écran, une plaque pré-remplie affiche :
- un cadre bleu « Proposition à vérifier : 🌫️ illisible — trop petite (30x18 px) » quand un statut est proposé. Si vous êtes d'accord, il suffit de cliquer sur le bouton correspondant ;
- un cadre bleu « Texte pré-rempli… » quand un texte est proposé ;
- un cadre orange « ⚠️ Hésitation : O/0 » quand certains caractères sont ambigus.

Le filtre **« Hésitations »** (barre latérale) ne montre que les plaques avec un doute : c'est par elles qu'il faut commencer.

Résultat de la lecture (289 plaques) :

| Proposition | Sara | Marwa | Total |
|---|---|---|---|
| Texte lu (plaque ordinaire) | 73 | 74 | 147 |
| Illisible | 27 | 36 | 63 |
| Fantaisie | 24 | 26 | 50 |
| Pas une plaque | 8 | 11 | 19 |
| Hors alphabet latin | 3 | 7 | 10 |
| **dont plaques avec une hésitation** | 45 | 58 | 103 |

**Deux sortes d'hésitations.** La plupart sont des « doutes de routine » : la forme est ambiguë, mais le format du pays tranche. Exemple : dans `KA04MG3921`, la 3e position est un numéro de district, donc un `0`. D'autres sont de **vraies hésitations** : la forme et le format se contredisent (`CHIO OSE` ou `CH10 OSE` ?), ou l'image est trop floue pour trancher. Ce sont celles-là à regarder en priorité.

**Pourquoi tant de plaques « illisibles » (63) ?** Beaucoup de plaques détectées font moins de 30 px de haut dans la photo (par ex. 23x13 px) : on ne distingue plus les caractères, même agrandis. Mieux vaut les écarter que deviner.

**Pourquoi « fantaisie » pour les mots personnalisés ?** Aux États-Unis, beaucoup de plaques portent un mot choisi par le propriétaire (`NOTACOP`, `LAMBO`). Ce sont de vraies lettres latines, mais la plaque ne suit aucun format, donc la règle « forme + format du pays » ne peut pas trancher les O/0 ou I/1. Si vous jugez qu'un mot personnalisé est parfaitement lisible, vous pouvez le **valider** au lieu de le marquer fantaisie : ses caractères serviront alors à l'apprentissage.

### Sauvegarde et reprise

- Le fichier CSV est réécrit **après chaque clic** sur un bouton d'action. L'écriture est « atomique » : on écrit d'abord un fichier temporaire, puis on le renomme. Ainsi, même si l'ordinateur s'éteint au mauvais moment, on a soit l'ancienne version complète, soit la nouvelle, jamais un fichier à moitié écrit.
- À la relance, l'outil s'ouvre sur **la première plaque non terminée** (non traitée ou « à vérifier »).
- Le filtre « Parcourir » (à gauche) permet de revoir les plaques « À vérifier », « Passées » ou « Toutes », et « Aller à » de sauter à une plaque précise. On peut toujours revenir sur une plaque déjà traitée et changer son statut.

Une sécurité : si l'on modifie le texte **sans appuyer sur Entrée** puis qu'on clique directement sur Valider, l'outil n'enregistre rien. Il affiche d'abord les paires du nouveau texte et demande de valider à nouveau. Sans cela, on validerait des paires qu'on n'a jamais vues.

### Les colonnes du fichier CSV

| Colonne | Exemple | Sens |
|---|---|---|
| `crop` | Cars0_0.png | La plaque recadrée (photo Cars0, plaque n° 0) |
| `image` | Cars0 | La photo d'origine |
| `groupe` | Cars0 | Le groupe de copies (pour garder les copies ensemble à l'étape 3) |
| `annotateur` | sara | Qui a annoté |
| `statut` | valide | Voir le tableau des statuts |
| `texte` | KL01CA2555 | Le texte de la plaque, normalisé |
| `n_segmentes` | 10 | Nombre de caractères découpés par la segmentation |
| `segmentation_ok` | 1 | 1 si `len(texte) == n_segmentes` **et** aucune case décochée (les caractères sont utilisables), sinon 0 |
| `caracteres_refuses` | 2;7 | Numéros des cases décochées (vide si aucune) ; une seule suffit pour exclure la plaque |
| `modifie_le` | 2026-12-04T03:07:12 | Date de la dernière modification (sert à la fusion) |
| `segmentation` | 2 | Version de la segmentation affichée au moment de l'annotation (vide = version 1, voir l'étape 2e). Le dataset redécoupe la plaque avec **cette** version, pour que chaque lettre retombe sur le bon caractère |

### La fusion

Quand nous avons toutes les deux fini (ou à n'importe quel moment, pour faire le point) :

```bash
python -m src.merge_annotations
```

Le script lit les deux fichiers et écrit `annotations/plates_annotations.csv` :
- une ligne par plaque annotée ;
- **une ligne par copie** : la plaque Cars147_0 reçoit le texte de Cars0_0, avec `copie_de = Cars0_0.png` ;
- si une plaque apparaît dans les deux fichiers (ce qui ne devrait pas arriver), la version la plus récente gagne et le conflit est affiché ;
- un résumé : nombre de plaques par statut, plaques utilisables, nombre de caractères étiquetés. Il avertit s'il reste des plaques « à vérifier ».

### Le test sur 5 plaques

On a fait une vraie séance dans le navigateur (avec un fichier de test, pas le vrai fichier d'annotation) :

| # | Plaque | Action | Résultat enregistré |
|---|---|---|---|
| 1 | Cars0 | Texte pré-rempli KL01CA2555 relu, 10 paires vérifiées, Valider | `valide`, 10/10, `segmentation_ok = 1` |
| 2 | Cars2 | Plaque floue (« PREAMP » à peine visible) → Illisible | `illisible`, texte vide |
| 3 | Cars4 | Pré-rempli PU18BES, 7 paires, Valider | `valide`, `segmentation_ok = 1` |
| 4 | Cars6 | Tapé « 802.11N » → 80211N (6 lettres pour 7 morceaux) → Valider | `valide`, texte gardé, `segmentation_ok = 0` |
| 5 | Cars8 | Pré-rempli G526JHD, 7 paires, Valider | `valide`, `segmentation_ok = 1` |

Après ces 5 plaques, la barre latérale indique « 5 / 159 plaques traitées ». Après un rechargement de la page, l'outil reprend bien à la 6e (Cars10). La fusion de ce fichier de test recopie correctement le texte sur les copies : Cars147 reçoit le texte de Cars0, Cars301 et Cars425 celui de Cars8.

![Après 5 plaques : reprise sur Cars10](images/annotation/annot_05_apres_5_plaques.png)

**Ce que le test a permis de corriger.** Sur Cars10, plaque photographiée de biais, les caractères étaient numérotés 7, 6, 5, 2 au lieu de 2, 7, 6, 5. En tapant « 2765 », on aurait donné la lettre « 2 » à l'image du 7. La règle de tri par lignes a été corrigée (voir étape 2c, section 7), et la capture ci-dessus montre le bon ordre. C'est aussi pour ce genre de cas que les cases à cocher existent : **toujours regarder les paires avant de valider.**

### Comment lire les résultats (à la fin de l'annotation)

- **Le nombre qui compte** : les caractères étiquetés, affichés par la fusion. Avec environ 330 plaques et une segmentation exacte pour 7 plaques sur 10 environ, on peut espérer de l'ordre de **1 000 à 1 500 caractères** étiquetés (estimation : 332 plaques × environ 60 % utilisables × environ 7 caractères).
- **Vérifier l'équilibre des classes** : certaines lettres (Q, O, I, Z…) sont rares sur les plaques. Si une classe a moins de 10 exemples, K-NN et SVM la reconnaîtront mal. On regardera la répartition à l'étape 3.
- **Les plaques avec `segmentation_ok = 0`** ne sont pas perdues : leur texte servira à évaluer la chaîne complète à l'étape 4.

---

## Étape 2e — Améliorer la segmentation (version 2)

> Les mesures sur la chaîne complète utilisent les annotations **PROVISOIRES** (non relues).

### Ce que fait l'étape

À l'étape 4, la segmentation causait **8 échecs sur 10**. On a testé six améliorations, **chacune seule**, puis combinées. On n'a gardé que celles qui aident vraiment, mesuré de trois façons :
1. **la référence** (43 plaques lues à la main) : nombre de plaques avec exactement le bon nombre de caractères ;
2. **les plaques provisoires valides** (107 plaques, copies exclues) : même mesure, sur un échantillon plus large et qui n'a pas servi à régler la segmentation ;
3. **la chaîne complète provisoire** (24 plaques de val) : on refait tout (dataset, classifieur, lecture des photos).

```bash
python -m src.segment_chars --ablation      # refait le tableau ci-dessous (outputs/segmentation_ablation.json)
```

![Version 1 et version 2](images/segmentation_v1_v2.jpg)

### Les six améliorations testées

**1. Écarter les bords pris pour des « 1 » (retenue).** Une bande bleue européenne, un drapeau ou un bord de cadre ressemble à un « 1 ». On examine le **premier** et le **dernier** caractère trouvés (au plus 2 de chaque côté) et on les retire s'ils ont l'air d'un bord :
- **couleur** : une bande bleue ou un bord rouge est beaucoup plus coloré que les vrais caractères, qui sont noirs ou blancs. On mesure la *saturation*, c'est-à-dire à quel point une couleur est vive (0 = gris, 255 = couleur pure). Exemple : 196 pour la bande bleue de Cars386, contre 74 en moyenne pour ses caractères. Au-delà de 60 points d'écart, c'est un bord ;
- sinon, pour une barre fine (largeur < 0,45 × hauteur), deux indices ensemble :
  - **isolée** (plus de 2 fois l'écart habituel entre deux caractères), ou à cheval sur son voisin ;
  - **et** mal alignée (son haut ou son bas dépasse de plus de 15 % de la ligne qui passe par les autres caractères, ou sa hauteur diffère de plus de 15 %), **ou** plus fine que le trait des vrais caractères.

  Un vrai « 1 » en bout de plaque (VHB431, AFR2011) est aligné et a le même trait que les autres : il est gardé.

**2. Séparer deux caractères collés (retenue).** Une tache de la bonne hauteur mais **au moins 1,6 fois plus large** qu'un caractère normal est sans doute faite de 2, 3 ou 4 caractères collés. On regarde sa **projection verticale**, c'est-à-dire le nombre de pixels blancs dans chaque colonne. Entre deux caractères collés, il y a un **creux** : une colonne avec peu d'encre. On coupe seulement si chaque coupe tombe dans un creux (moins de 35 % de l'encre d'une colonne normale), et on essaie 2 morceaux avant 3. Exemple : « 34 » collés sur TN21AT8349.
   *Garde-fou ajouté après mesure :* la première version coupait le « HM » de BYHM136 en 3 morceaux et découpait le cadre de « V·8 ». La règle des creux et l'exigence d'au moins 3 caractères de référence ont supprimé ces erreurs.

**3. Redresser les plaques penchées (non retenue).** On estime l'angle avec la droite qui passe par le bas des caractères, puis on tourne l'image (entre 3° et 30°). L'angle est bien trouvé : il reste moins de 1° après rotation. Mais cela **n'ajoute aucune plaque correcte** et fait **baisser** la précision par caractère de la chaîne complète (0,898 → 0,875). Les plaques penchées de nos photos ont surtout des caractères collés ou trop petits, pas un problème d'angle. Et la rotation abîme un peu les caractères que le classifieur connaît droits.

**4. Effacer les traits du cadre (non retenue).** On efface les traits horizontaux et verticaux très longs. C'est nuisible : 27/43 au lieu de 31/43, car cela coupe aussi des morceaux de caractères.

**5. Recoller un caractère coupé en deux (non retenue).** Le « M » de MH01BB550 se coupe en deux traits « 1 1 ». Mais dans nos données, un « M » coupé et un vrai « 11 » (AFR2011) ont **la même largeur et le même écart** : aucune règle simple ne les distingue, et un recollage raterait les vrais « 11 ». Seules 2 plaques sur 150 sont concernées : on ne fait rien.

**6. Plaques sur deux lignes (non retenue).** On a essayé de vérifier les hauteurs ligne par ligne, puis d'abaisser la hauteur minimale. C'est **sans effet** (0 plaque gagnée), voire nuisible (−3). Les petits caractères de la ligne du haut font moins de 15 % de la hauteur du recadrage, et certaines mises en page (« MH14 / GN » à côté d'un grand « 9239 ») mélangent les lignes. Ce n'est pas faisable simplement.

### Les mesures

**Nombre de caractères exact :**

| Configuration | Référence (43) | Provisoires (107) |
|---|---|---|
| Version 1 | 31 (72 %) | 65 (61 %) |
| + bords | 36 (+5, −0) | 75 (+11, −1) |
| + collés | 32 (+1, −0) | 68 (+3, −0) |
| + redressement | 31 (+0, −0) | 64 (+0, −1) |
| + effacer le cadre | 27 (+1, −5) | 50 (+2, −17) |
| + recoller | 31 (+0, −0) | 65 (+0, −0) |
| + deux lignes | 31 (+0, −0) | 65 (+1, −1) |
| **Version 2 = bords + collés** | **37 (86 %)** (+6, −0) | **78 (73 %)** (+14, −1) |

Les colonnes « + » et « − » comptent les plaques gagnées et perdues par rapport à la version 1. La plaque perdue (9214) n'était juste **que par chance** en version 1 : une barre du cadre comptait pour un caractère, alors que « 92 » collés n'en faisaient qu'un.

**Chaîne complète provisoire (24 plaques de val, avec correction par format) :**

| Configuration | Réentraînée : plaques exactes / précision caractère | Même classifieur (v1) : exactes / précision | Échecs de segmentation |
|---|---|---|---|
| Version 1 | 14 / 0,847 | 14 / 0,847 | 8 |
| + bords | 17 / 0,881 | 16 / 0,869 | 5 |
| + collés | 14 / 0,886 | 14 / 0,869 | 7 |
| **Version 2 (bords + collés)** | **16 / 0,898** | **16 / 0,892** | **4** |
| v2 + redressement | 17 / 0,875 | 15 / 0,864 | 4 |
| v2 + deux lignes | 16 / 0,898 | 16 / 0,892 | 4 |

- La colonne « même classifieur » garde le classifieur de la version 1 et ne change que la segmentation : elle isole l'effet du découpage.
- Le nombre de plaques exactes bouge d'**une plaque** selon le réentraînement : sur 24 plaques, c'est du bruit. On a donc décidé sur la **précision par caractère** et le **nombre d'échecs de segmentation**, qui sont les meilleurs pour la version 2 dans les deux colonnes.

### La version de segmentation est enregistrée avec chaque annotation

**Le problème.** Une plaque annotée avec la version 1 a, par exemple, `n_segmentes = 10` et 10 cases cochées. Si on la redécoupe avec la version 2 et qu'on trouve 9 caractères, les lettres ne correspondent plus. `build_char_dataset` l'écarte alors, et une plaque validée est perdue. Pire, si le nombre ne changeait pas mais que les boîtes changeaient, une lettre pourrait tomber sur le mauvais caractère.

**Combien de plaques sont concernées ?** Sur les 477 recadrages :
- **77 changent de nombre de caractères** ;
- **aucun** ne garde le même nombre avec des boîtes différentes ;
- parmi ces 77, **8 recadrages (4 plaques : 9214, MCB025, POOSILVR, P018299)** avaient le bon compte en version 1 et ne l'ont plus. Dans les 4 cas, le compte était juste **par chance**, avec des boîtes fausses. D'après les règles d'annotation, ces plaques devaient de toute façon être refusées ;
- dans l'autre sens, **33 recadrages** qui étaient faux en version 1 deviennent justes.

**La solution.** L'outil enregistre maintenant la version dans la colonne `segmentation`. Le dataset redécoupe chaque plaque avec **la version qui était affichée** lors de sa validation. Les lignes déjà faites n'ont pas cette colonne : elles sont lues comme version 1. Résultat : **aucune plaque déjà annotée n'est écartée**, et ses caractères sont identiques au pixel près à ceux d'avant (c'est vérifié par un test).

**Récupérer des plaques.** Le filtre **« Segmentation améliorée »** de l'outil d'annotation liste les plaques validées en version 1 qui étaient mal découpées et que la version 2 découpe au bon nombre de caractères. Il suffit de vérifier les caractères et de revalider pour qu'elles servent à l'apprentissage.

### Une correction de reproductibilité au passage

En comparant les configurations, on a vu un même réglage donner 16 ou 17 plaques exactes selon l'ordre d'exécution des scripts. La cause : quand on importe ultralytics (YOLO), il change le nombre de « threads » d'OpenCV, c'est-à-dire le nombre de calculs menés en parallèle. Or la rotation et le redimensionnement d'OpenCV ne donnent pas **exactement** les mêmes pixels selon ce réglage. Les images augmentées de l'étape 3 changeaient donc légèrement. L'augmentation force maintenant un réglage fixe : deux exécutions donnent exactement le même résultat, dans n'importe quel ordre.

---

## Étape 3 — Reconnaître chaque caractère : K-NN et SVM

### Ce que fait l'étape

À ce stade, on sait découper une plaque en petites images de caractères. Il reste à dire **quelle lettre ou quel chiffre** chaque petite image représente : c'est un problème de **classification** à 36 classes (0-9 et A-Z).

On apprend cela à partir d'exemples étiquetés (les caractères de nos plaques annotées), en comparant :
- deux façons de **décrire** un caractère par des nombres : les **pixels bruts** et **HOG** ;
- deux **classifieurs** : **K-NN** et **SVM**.

Soit 4 combinaisons, toutes réglées et évaluées de la même façon.

Trois scripts :

```bash
python -m src.build_char_dataset     # 1. fusion des annotations -> dataset de caractères 20x20
python -m src.train_classifier       # 2. K-NN / SVM x pixels / HOG, réglage, évaluation, sauvegarde
python -m src.augment                # figure de l'augmentation (docs/images/augmentation_example.png)
python -m src.features --figure      # figure explicative de HOG (docs/images/hog_example.png)
```

> **Statut actuel : résultats PROVISOIRES.** L'annotation n'est pas finie. En attendant, on a entraîné et évalué toute la chaîne sur des **annotations provisoires** (`--source provisional`, section 3.10) : ce sont les propositions de lecture qui n'avaient **aucune hésitation**, pas encore relues par Sara et Marwa. Les chiffres des sections 3.12 et 4 donnent un **ordre de grandeur**, pas les résultats finaux. Quand l'annotation sera finie, une seule commande refait tout : `python -m src.run_all --source annotations`.

### 3.1 Construire le dataset de caractères

**Quelles plaques ?** Celles au statut « valide » avec `segmentation_ok = 1` : autant de lettres que de caractères découpés, et aucune case décochée. Le i-ème caractère reçoit la i-ème lettre. Les **copies** d'une photo sont ignorées : ce sont exactement les mêmes pixels, elles n'apprendraient rien de plus.

**Une vérification de sécurité.** Chaque plaque est re-segmentée au moment de construire le dataset. Si le nombre de caractères a changé depuis l'annotation (par exemple parce qu'on a modifié la segmentation entre-temps), la plaque est écartée et signalée. Sans cela, les lettres pourraient se décaler.

**Normalisation à 20x20 en gardant les proportions.** Un classifieur veut des entrées **toutes de la même taille**. Pour chaque caractère :
1. on le recadre au plus près de ses pixels blancs ;
2. on le pose au centre d'un **carré noir** (avec 10 % de marge) ;
3. on réduit ce carré en 20x20.

Exemple chiffré : un « 1 » découpé fait 100 px de haut et 25 px de large. Le carré fait 100 × 1,2 = 120 px de côté, et le « 1 » est posé au milieu. Réduit en 20x20, le « 1 » fait environ 17 px de haut et 4 px de large : il **reste fin**. Si on l'avait étiré directement en 20x20, il serait devenu un pavé blanc de 20x20, impossible à distinguer d'un « 0 » rempli ou d'un « 8 » épais.

**Pourquoi 20x20 plutôt que 28x28 ?** On a mesuré la taille des caractères **dans les photos d'origine** (avant agrandissement) : **14 px de haut en médiane**, et 72 % font moins de 20 px. En 20x20, on garde donc déjà toute l'information réelle ; passer à 28x28 ne ferait qu'ajouter des pixels **inventés** par l'agrandissement, avec presque 2 fois plus de dimensions (784 contre 400), ce qui ralentit K-NN. L'option `--size 28` existe si on veut le vérifier.

**Découpage train / test par groupes de photos.** On reprend le découpage du détecteur (`annotations/image_groups.csv`) : les photos de « train » donnent les caractères d'entraînement, celles de « val » donnent les caractères de **test**. Deux raisons :
- **pas de fuite** : tous les caractères d'une photo, et de ses copies, sont du même côté (voir la section « fuite de données ») ;
- **cohérence pour l'étape 4** : les photos de test n'ont été vues ni par YOLO ni par le classifieur, donc on pourra mesurer la chaîne complète sur des photos vraiment nouvelles.

Le script vérifie qu'aucun groupe n'est à cheval (`groupes à cheval : 0`).

**Répartition des classes et classes rares.** Le script affiche le nombre de caractères par classe (train / test) et produit `outputs/char_dataset_<source>_classes.png`. Une classe avec **moins de 10 exemples d'entraînement** est dite « rare » : K-NN et SVM la reconnaîtront mal. Sur les plaques, certaines lettres sont rares (Q, O, I, Z…), et les chiffres sont beaucoup plus fréquents que les lettres. La solution retenue (augmentation de données et caractères synthétiques, sur le train uniquement) est expliquée en section 3.11.

### 3.2 Première description : les pixels bruts

C'est la façon la plus simple de transformer une image en nombres : on **aligne les 400 pixels** (20 lignes de 20) en une seule liste, et on divise par 255 pour que chaque valeur soit entre 0 (noir) et 1 (blanc).

Deux caractères se ressemblent si leurs listes se ressemblent, case par case. **Le problème** : un « 7 » décalé d'un seul pixel vers la droite a ses pixels blancs dans des cases différentes. Pour les pixels bruts, c'est presque un autre caractère, alors que pour nous c'est le même.

### 3.3 Deuxième description : HOG (histogrammes de gradients orientés)

![HOG sur trois caractères](images/hog_example.png)

HOG signifie *Histogram of Oriented Gradients*. L'idée : au lieu de regarder **où** sont les pixels blancs, on regarde **dans quelles directions vont les bords**, zone par zone.

1. **Le gradient** (colonne du milieu) : en chaque pixel, on mesure dans quelle direction l'image passe du sombre au clair, et à quel point. Sur le bord gauche d'un trait vertical, le gradient pointe vers la droite. Sur le haut du « 7 », il pointe vers le haut ou vers le bas.
2. **Les cellules** (grille orange) : on coupe l'image 20x20 en 4x4 = 16 **cellules** de 5x5 pixels.
3. **L'histogramme** (colonne de droite) : dans chaque cellule, on range les 25 gradients dans **9 cases d'orientation** de 20° chacune (0-20°, 20-40°, … 160-180°). Chaque pixel ajoute sa force de gradient à la case de son orientation. Exemple : un pixel dont le gradient vaut 0,8 et pointe à 5° ajoute 0,8 à la case « 0-20° ». Sur la figure, chaque cellule montre ses 9 cases sous forme de traits : un **trait long = un bord fréquent dans cette direction**. On reconnaît le trait horizontal en haut du « 7 », puis sa diagonale ; les deux montants verticaux du « A » ; les bords horizontaux et verticaux du « 0 ».
4. **La normalisation par blocs** : on regroupe les cellules par **blocs de 2x2**, et on divise les 36 valeurs du bloc par leur « longueur » totale. Ainsi, un caractère pâle et un caractère très contrasté donnent les mêmes valeurs. Il y a 3x3 = 9 positions de bloc (les blocs se chevauchent), d'où **9 blocs × 4 cellules × 9 orientations = 324 nombres**.

**Pourquoi HOG peut faire mieux que les pixels :**
- un décalage d'un pixel change peu l'histogramme d'une cellule de 5x5 : HOG est **tolérant aux petits décalages** ;
- un trait plus épais ou plus fin garde les **mêmes directions de bords** ;
- la normalisation par blocs le rend **insensible au contraste**.

### 3.4 Premier classifieur : K-NN (les k plus proches voisins)

**Principe :** pour reconnaître un nouveau caractère, on cherche dans la base d'entraînement les **k caractères les plus ressemblants**, et on leur fait voter.

Exemple chiffré avec k = 3 : les 3 voisins les plus proches d'un caractère inconnu sont un « 8 » (distance 2,1), un « B » (distance 2,4) et un « 8 » (distance 2,6). Le vote donne 2 voix pour « 8 » contre 1 pour « B » : la réponse est **« 8 »**.

La « distance » est la distance euclidienne entre les deux listes de nombres : on fait la différence case par case, on met au carré, on additionne, puis on prend la racine.

**Hyperparamètres réglés** (un hyperparamètre est un réglage choisi *avant* l'apprentissage, et non appris à partir des données) :
- **k** (1, 3, 5, 7, 9) : le nombre de voisins qui votent. Avec k = 1, on copie la réponse du voisin le plus proche : c'est très sensible à une erreur d'étiquette. Avec un grand k, le vote est plus stable, mais une classe rare (3 exemples) se fait écraser par les classes fréquentes ;
- **weights** : `uniform` donne une voix à chaque voisin ; `distance` donne plus de poids aux voisins proches (poids = 1 / distance). Dans l'exemple, le « 8 » à 2,1 pèserait 0,48 et le « B » à 2,4 pèserait 0,42.

K-NN n'a **rien à apprendre** : il garde toute la base en mémoire, et tout le calcul se fait au moment de la prédiction.

### 3.5 Deuxième classifieur : SVM (machine à vecteurs de support)

**Principe, avec 2 classes :** imaginez les caractères comme des points dans un espace (un axe par nombre de la description). La SVM cherche la **frontière** qui sépare les « 8 » des « B » en laissant **la plus grande marge possible** de chaque côté. Les points les plus proches de la frontière, ceux qui la « soutiennent », sont les **vecteurs de support**. Avec 36 classes, scikit-learn entraîne une SVM par paire de classes (« 8 contre B », « 8 contre 3»…) et fait voter toutes ces SVM.

**Hyperparamètres réglés :**
- **le noyau** :
  - `linear` : la frontière est une droite (un plan en grande dimension) ;
  - `rbf` (gaussien) : la frontière peut **se courber** autour des groupes de points. Utile si, par exemple, les « 1 » fins et les « 1 » avec empattement forment deux petits groupes séparés.
- **C** (0,01 à 100) : le prix d'une erreur sur les données d'entraînement.
  - Petit C : on accepte quelques erreurs pour garder une marge large, et le modèle généralise mieux s'il y a du bruit (des étiquettes fausses, des caractères mal découpés).
  - Grand C : la frontière se tord pour classer juste chaque exemple d'entraînement, avec un risque de **sur-apprentissage** (apprendre le bruit par cœur).
- **gamma** (noyau rbf seulement) : le **rayon d'influence** de chaque exemple.
  - Petit gamma : chaque exemple influence une large zone, et les frontières sont douces.
  - Grand gamma : chaque exemple n'influence que son voisinage immédiat, et les frontières deviennent tortueuses, jusqu'à entourer chaque point (sur-apprentissage).
  - `scale` est une valeur automatique : 1 / (nombre de dimensions × variance des données).

**Mise à l'échelle.** Pour la SVM, chaque dimension est d'abord centrée et réduite (`StandardScaler` : moyenne 0, écart-type 1), car C et gamma dépendent de l'échelle des nombres. K-NN n'en a pas besoin ici : les pixels sont déjà entre 0 et 1, et HOG est déjà normalisé par blocs.

### 3.6 Régler sans tricher : GridSearchCV et validation croisée par groupes

**Le problème.** Pour choisir k, C ou gamma, il faut essayer plusieurs valeurs et garder la meilleure. Mais si on les compare sur le **test**, on choisit la valeur qui marche le mieux *sur ces images-là* : le test n'est plus une surprise, et son score devient trop optimiste. Le test doit rester **intact jusqu'au bout**.

**La validation croisée (5 plis).** On découpe le **train seul** en 5 parts. Chaque valeur d'hyperparamètre est essayée 5 fois : on apprend sur 4 parts et on mesure sur la 5e, en changeant à chaque fois la part mise de côté. Le score retenu est la **moyenne des 5 mesures**.

**GridSearchCV** fait cela automatiquement pour **toutes les combinaisons** d'une grille :
- **K-NN :** 5 valeurs de k × 2 pondérations = 10 combinaisons, donc 50 apprentissages ;
- **SVM :** 4 combinaisons linéaires (4 valeurs de C) + 15 combinaisons rbf (3 valeurs de C × 5 valeurs de gamma) = 19 combinaisons, donc 95 apprentissages.

**Pourquoi « par groupes » (GroupKFold) ?** Sur la plaque `KL01CA2555`, il y a **trois « 5 »** : même police, même éclairage, même flou. Si un « 5 » est dans les 4 parts d'apprentissage et un autre dans la part de mesure, le modèle reconnaît un quasi-jumeau : la mesure est trop facile. C'est la même fuite que pour YOLO, mais à l'échelle des caractères. **GroupKFold** met tous les caractères d'une même photo (et de ses copies) **dans la même part**. Chaque mesure se fait donc sur des photos que le modèle n'a pas vues pendant cet essai.

### 3.7 Choisir le meilleur modèle, puis l'évaluer

1. Pour chacune des 4 combinaisons, GridSearchCV garde ses meilleurs hyperparamètres (meilleure moyenne en validation croisée).
2. Le **meilleur des 4** est choisi sur ce score de validation croisée, **jamais sur le test**.
3. On mesure les 4 combinaisons sur le **test**. L'**accuracy** est la part de caractères bien reconnus : 180 bons sur 200 donnent 0,90.
4. Le meilleur modèle est sauvegardé avec `joblib` dans `models/char_classifier.joblib` (`models/char_classifier_provisional.joblib` pour la source provisoire). Le fichier contient le modèle (mise à l'échelle comprise), le type de description (pixels ou HOG), la taille 20x20 et les réglages HOG : l'étape 4 aura tout ce qu'il faut pour décrire un nouveau caractère exactement de la même façon.

### 3.8 Comment lire les résultats

- **Le tableau** (`outputs/classifier_<source>_results.md`) donne, pour les 4 combinaisons : le nombre de dimensions, l'accuracy en validation croisée (± son écart-type d'un pli à l'autre), l'accuracy sur le test et les meilleurs hyperparamètres.
  - Un **grand écart-type** (par ex. ± 0,09) veut dire que le score dépend beaucoup des photos du pli : il faut plus de données avant de comparer finement.
  - Si l'accuracy test est **nettement plus basse** que celle de la validation croisée, le modèle s'est trop adapté aux photos d'entraînement.
- **La matrice de confusion** (`..._confusion.png`) : une ligne par vraie classe, une colonne par classe prédite. La **diagonale** compte les bonnes réponses ; une case **hors diagonale**, par exemple ligne « 8 », colonne « B », compte les « 8 » pris pour des « B ».
- **Les paires les plus confondues** (`..._confused_pairs.json`) et **la galerie d'erreurs** (`..._errors.png`) montrent les caractères mal reconnus, avec le nom de leur plaque. On s'attend à retrouver les paires difficiles des règles d'annotation (O/0, I/1, B/8, S/5), ce qui confirmera qu'il faut s'aider du **format de la plaque** à l'étape 4.
- **La galerie d'exemples** (`outputs/char_dataset_<source>_samples.png`) permet de repérer des étiquettes fausses : un « M » coupé en deux étiqueté « M », par exemple, signale une plaque qu'il aurait fallu refuser.

### 3.9 Ce qui a été vérifié sur les données de référence

Sur les 43 plaques de référence :
- 31 plaques gardées (12 écartées, car leur nombre de caractères découpés ne correspond pas à leur texte) ;
- 242 caractères : 206 en train (27 photos) et 36 en test (4 photos), et aucun groupe à cheval ;
- les 4 combinaisons s'entraînent avec GridSearchCV + GroupKFold à 5 plis, en quelques secondes ;
- le tableau, la matrice de confusion, les paires confondues, la galerie d'erreurs et le modèle sauvegardé sont bien produits.

**Aucune conclusion n'est à tirer des scores obtenus** : 36 caractères de test venant de 4 photos, et 29 classes sur 36 avec moins de 10 exemples, c'est beaucoup trop peu. La comparaison K-NN / SVM et pixels / HOG se fera sur les vraies annotations.

### 3.10 Les annotations provisoires (en attendant l'annotation définitive)

**Pourquoi ?** Pour avancer sur les étapes 3 et 4 sans attendre la fin de l'annotation. Le script `python -m src.provisional_annotations` construit `annotations/plates_provisional.csv` (fichier séparé : **`plates_sara.csv` et `plates_marwa.csv` ne sont jamais modifiés**).

**Ce qui est gardé** (par ordre de priorité) :
1. les plaques déjà terminées par Sara ou Marwa, s'il y en a (lecture seule) ;
2. les **propositions de lecture** (`plates_proposals.csv`) lues **sans hésitation**, ainsi que les plaques « fantaisie » (plaques personnalisées comme `LAWYER`) dont chaque caractère est parfaitement lisible ;
3. les lectures de référence des pays dont le format officiel permet de trancher O/0 ou I/1 (Inde, Royaume-Uni…).

**Ce qui est exclu :** toute proposition avec une hésitation (« B ou 8 ? »), les plaques illisibles, hors alphabet latin, « pas une plaque », et les fantaisie stylisées (symbole, lettre masquée, police décorative). Le texte d'une plaque est ensuite recopié sur ses copies (même photo en double).

**Résultat :** sur 332 plaques, **107 sont gardées** (78 propositions et 29 références). Les exclusions se répartissent ainsi :
- 112 avec une hésitation ;
- 63 illisibles ;
- 19 qui ne sont pas des plaques ;
- 10 hors alphabet latin ;
- 7 fantaisie stylisées ;
- 14 références écartées.

Parmi les 107 plaques gardées, 78 sont bien découpées (`segmentation_ok = 1`) avec la segmentation version 2 (étape 2e). Elles donnent **572 caractères** : 425 en train (58 photos) et 147 en test (20 photos). Avec la version 1, c'était 65 plaques et 475 caractères.

**La limite à garder en tête :** ces étiquettes n'ont pas été relues. Quelques-unes sont sûrement fausses (un « 9 » cassé en deux, un « M » coupé). Toutes les figures et tous les tableaux qui en viennent portent la mention **« PROVISOIRE — annotations non relues »**.

### 3.11 Les classes rares : augmentation et caractères synthétiques

![Augmentation et synthétiques](images/augmentation_example.png)

**Le constat** (`outputs/char_dataset_provisional_classes.png`) :

![Répartition des classes](images/provisoire/classes.png)

- les chiffres sont fréquents (le « 1 » a 35 exemples d'entraînement), les lettres beaucoup moins ;
- **18 classes sur 36 ont moins de 10 exemples** d'entraînement (Z en a 2, I 3, F 4) ;
- **Q n'apparaît jamais** (Q est souvent interdit sur les plaques, car trop proche de O et 0).

Avec 2 « Z » seulement, K-NN ne peut reconnaître un « Z » que s'il ressemble à l'un des deux ; et un classifieur ne peut **jamais** répondre « Q » s'il n'en a jamais vu.

**Les deux remèdes, utilisés seulement pour l'entraînement :**
1. **Augmentation de données** (`src/augment.py`) : à partir d'un vrai caractère, on fabrique des variantes plausibles :
   - une rotation de −7° à +7°, comme une plaque un peu penchée ;
   - un changement d'échelle de 0,9 à 1,1 et un décalage de ±1 pixel, comme un découpage un peu différent ;
   - un trait un peu plus épais ou plus fin.

   On complète chaque classe jusqu'à **40 exemples**. Exemple : le « Z » (2 vrais exemples) reçoit 38 variantes, et le « 1 » (35 exemples) en reçoit 5. Cela fait 975 exemples augmentés en tout.
2. **Caractères synthétiques** : on **dessine** les 36 caractères avec des polices proches de celles des plaques (DIN, Arial Narrow, Tahoma… selon les polices présentes sur l'ordinateur). On les traite ensuite exactement comme un vrai caractère (binarisation, carré centré 20x20) et on leur ajoute une petite variation. Il y a 20 synthétiques par classe, soit 720 en tout. C'est **le seul moyen d'avoir des « Q »**.

**Pourquoi pas autre chose ?**
- **Regrouper O, 0 et Q** dans une seule classe : on perdrait l'information, alors que la correction par format (étape 4) sait justement trancher O/0.
- **Pondérer les classes rares** : cela ne crée aucun nouvel exemple. Un seul « F » reste un seul « F ».

**La règle d'or : on ne teste que sur du vrai.** Le **test** ne contient que de vrais caractères de photos jamais vues. Pendant la validation croisée, c'est pareil : chaque pli de validation ne contient que de vrais caractères. Une variante augmentée reste du même côté que la photo de son original, sinon on mesurerait le modèle sur le quasi-jumeau d'un exemple qu'il a appris. Les synthétiques, eux, sont toujours du côté apprentissage.

**Choisir sans tricher.** On compare trois variantes de l'entraînement : vrais seuls, + augmentation, + augmentation + synthétiques. Le choix se fait sur le **score de validation croisée**, comme pour les hyperparamètres, jamais sur le test.

### 3.12 Résultats PROVISOIRES

> **PROVISOIRE — annotations non relues.** Ordre de grandeur seulement. Segmentation version 2 (étape 2e).

Commande : `python -m src.train_classifier --source provisional` (environ 15 secondes).

**Comparaison des variantes d'entraînement** (meilleure des 4 combinaisons pour chaque variante) :

| Variante | Exemples d'apprentissage | Meilleure accuracy CV | Accuracy test correspondante |
|---|---|---|---|
| vrais caractères seuls | 425 | 0,851 (SVM + HOG) | 0,878 |
| + augmentation | 1 400 | 0,875 (SVM + HOG) | 0,925 |
| + augmentation + synthétiques | 2 120 | **0,894** (SVM + HOG) | **0,939** |

**Les 4 combinaisons avec la variante retenue (augmentation + synthétiques) :**

| Classifieur | Features | Accuracy CV (± écart-type) | Accuracy test | Meilleurs hyperparamètres |
|---|---|---|---|---|
| K-NN | pixels bruts | 0,809 (± 0,054) | 0,891 | k = 1 |
| SVM | pixels bruts | 0,870 (± 0,073) | 0,932 | noyau rbf, C = 100, gamma = scale |
| K-NN | HOG | 0,833 (± 0,037) | 0,912 | k = 5, pondéré par la distance |
| **SVM** | **HOG** | **0,894 (± 0,053)** | **0,939** | noyau rbf, C = 10, gamma = 0,001 |

**Ce qu'on peut en dire :**
- **La SVM bat K-NN** (0,87 à 0,89 contre 0,81 à 0,83 en validation croisée). K-NN dépend d'un seul ou de quelques exemples proches, alors que la SVM apprend une frontière à partir de tous les exemples.
- **Les synthétiques aident** : +4 points en validation croisée par rapport aux vrais caractères seuls (0,851 → 0,894). Ils rendent aussi possible la classe Q.
- **Pixels ou HOG avec la SVM : pas de vainqueur net.** HOG est devant (0,894 contre 0,870), mais l'écart est inférieur à l'écart-type (± 0,05 à 0,07). Avec la segmentation version 1, c'étaient les pixels qui étaient devant (0,900 contre 0,894). Le choix bascule d'un jeu de données à l'autre : les deux se valent. Le modèle retenu, choisi sur la validation croisée, est maintenant **SVM + HOG**.
- **Le test (138 bons sur 147) est un peu meilleur que la validation croisée.** 147 caractères donnent une marge d'incertitude d'environ ± 4 points.

**Les erreurs sur le test** (9 sur 147) :

![Matrice de confusion](images/provisoire/confusion.png)

![Erreurs](images/provisoire/erreurs_caracteres.png)

- **2 × « 0 » lu « O » et 1 × « 8 » lu « B »** : ce sont exactement les confusions prévues dans les règles d'annotation. L'étape 4 les corrige toutes les trois grâce au format indien.
- **« 1 » lu « I »** (un « 1 » sans empattement) : également corrigé à l'étape 4.
- **2 × « M » lu « H »** (MH15BD8877, KA05MG1909) : un M étroit dont les diagonales sont floues ressemble à un H. Le format ne peut rien y faire, car M et H sont deux lettres.
- **« N » lu « M » et « A » lu « 1 »** sur TN21AT8349 : une plaque penchée et petite, dont les caractères viennent d'être séparés par la version 2. Ils sont étroits et déformés.
- **« 1 » lu « 7 »** sur une plaque américaine (1CDAF) à la police inhabituelle.

---

## Étape 4 — De la photo au texte : la chaîne complète

> **PROVISOIRE — annotations non relues.** Les chiffres de cette étape viennent du classifieur provisoire (section 3.12) et de 24 plaques de test seulement. Ils utilisent la segmentation version 2 (étape 2e).

### Ce que fait l'étape

`src/recognize.py` enchaîne tout ce qui précède sur une photo :

```
photo ─► 320x320 (letterbox) ─► YOLOv8n ─► plaque recadrée (+ marge de 25 %)
      ─► segmentation (contours, version 2) ─► chaque caractère en 20x20 ─► SVM ─► « KAO3MG27B4 »
      ─► correction par format de pays ─► « KA03MG2784 »
```

**La démo :**

```bash
python -m src.recognize --image data/raw/images/Cars111.png           # ouvre une fenêtre
python -m src.recognize --image ma_photo.jpg --no-show                # enregistre seulement
python -m src.recognize --image ma_photo.jpg --no-correction          # sans la correction par format
```

Le terminal affiche le texte de chaque plaque. L'image annotée (boîte verte + texte + confiance de YOLO) est enregistrée dans `outputs/recognize_<nom>.png`. Si le classifieur utilisé est le provisoire, la mention « PROVISOIRE » est écrite sur l'image.

![Démo sur Cars111](images/provisoire/demo_Cars111.jpg)

Le classifieur utilisé par défaut est `models/char_classifier.joblib` (vraies annotations). S'il n'existe pas encore, c'est `models/char_classifier_provisional.joblib`.

### 4.1 La correction par format de pays

**Le problème.** Le classifieur regarde chaque caractère **seul**. Un « 8 » un peu flou ressemble à un « B », et rien ne lui dit qu'à cette position il ne peut y avoir qu'un chiffre. Sur le test, les erreurs « 0 → O », « 8 → B » et « 1 → I » étaient toutes dans des plaques indiennes.

**L'idée.** Certains pays ont un format fixe. On note L pour une lettre et D pour un chiffre :
- **Inde** : État (2 lettres) + district (1 ou 2 chiffres) + série (0 à 3 lettres) + numéro (4 chiffres). Par exemple `MH15BD8877` = `LL DD LL DDDD`.
- **Royaume-Uni** (depuis 2001) : `LLDDLLL`, par exemple `VX54FVL`.

**L'algorithme, prudent exprès :**
1. Si le texte lu respecte déjà un format, on ne touche à rien.
2. Sinon, on cherche un format de même longueur où **au plus 2 positions** ont le mauvais type (une lettre là où il faut un chiffre, ou l'inverse). Au-delà, la plaque est sûrement d'un autre pays.
3. Pour l'Inde, les 2 premières lettres doivent former un vrai code d'État (MH, KL, TN…).
4. À chaque position fautive, on ne remplace le caractère que par un **sosie** : 0 ↔ O/D/Q, 1 ↔ I/L/J/T, 8 ↔ B, 5 ↔ S, 2 ↔ Z, 6 ↔ G, 4 ↔ A, 7 ↔ T. Parmi les sosies du bon type, on prend celui auquel le classifieur donne le meilleur score.
5. Si deux formats proposent des corrections différentes, on s'abstient.

**Exemple chiffré : Cars219.** Le classifieur lit `KAO3MG27B4`.
- C'est 10 caractères, de types `LLLDLLDDLD`. Le format indien de 10 caractères avec 2 lettres de série est `LLDDLLDDDD`.
- Les positions 2 (« O ») et 8 (« B ») sont des lettres là où il faut des chiffres : 2 conflits, ce qui est accepté. `KA` est un code d'État (Karnataka).
- Le sosie chiffre de « O » est « 0 », celui de « B » est « 8 ». Le résultat est `KA03MG2784`, c'est-à-dire la bonne réponse.

**Est-ce que ça aide vraiment ?** On a mesuré avec et sans (tableau plus bas).
- **Segmentation version 2 : 3 corrections appliquées, 3 utiles, 0 nuisible.** Elles réparent des plaques indiennes : Cars219 (O → 0, B → 8), Cars24 (I → 1) et Cars97 (O → 0 ; cette plaque reste fausse à cause d'un M lu H).
- **Avec la version 1 : 5 corrections, 3 utiles, 1 neutre, 1 nuisible.** La nuisible touchait une plaque fantaisie américaine **déjà mal découpée** (Cars6), qui était fausse de toute façon.

La correction est donc **activée par défaut**. Une première version sans la règle des sosies changeait aussi des caractères absurdes (un J en 2, un 9 en D) : la règle 4 a été ajoutée pour l'empêcher.

*Biais à connaître :* on a décidé de garder la correction en regardant ces mêmes 24 plaques de test. Les règles ont été écrites à l'avance (formats officiels, sosies), donc le biais est faible, mais il faudra le confirmer sur les vraies annotations.

### 4.2 Comment on évalue

**Sur quelles photos ?** Les photos de **validation du détecteur**. Elles n'ont été vues ni par YOLO pendant son entraînement, ni par le classifieur : ses caractères de test viennent de ces mêmes photos. On garde chaque plaque dont le texte est connu (statut « valide »), **copies exclues** pour ne pas compter deux fois la même photo. Avec les annotations provisoires, cela fait **24 plaques et 176 caractères**.

**Comment on relie une lecture à sa vérité ?** On relance toute la chaîne sur la photo, sans rien réutiliser des étapes précédentes. Puis on associe la plaque détectée à la plaque annotée si leurs boîtes se recouvrent bien (IoU ≥ 0,5).

**Trois mesures :**
- **La distance d'édition** (Levenshtein) : le nombre minimal de caractères à ajouter, supprimer ou remplacer pour passer de la lecture à la vérité. Par exemple, `11H01BB550` contre `MH01BB550` donne 2 : on remplace le premier « 1 » par « M » et on supprime le second « 1 ».
- **La précision par caractère** = 1 − (somme des distances / nombre de vrais caractères). Par exemple, 18 erreurs sur 176 caractères donnent 1 − 18/176 = 0,898.
- **Le pourcentage de plaques entièrement correctes** : c'est la mesure la plus exigeante, car une seule erreur suffit à rater la plaque.

**La cause de chaque échec**, dans cet ordre :
1. **détection** : YOLO ne trouve pas la plaque ;
2. **segmentation** : le nombre de caractères découpés n'est pas le bon (caractère coupé en deux, bord ou logo pris pour un caractère…) ;
3. **classification** : le découpage est bon, mais un caractère est mal reconnu.

### 4.3 Résultats PROVISOIRES

Commande : `python -m src.recognize --evaluate --source provisional` (environ 5 secondes). Segmentation version 2.

| | Plaques | Précision par caractère | Plaques entièrement correctes | Distance d'édition moyenne |
|---|---|---|---|---|
| Sans correction par format | 24 | 0,875 | 14 (58,3 %) | 0,92 |
| **Avec correction par format** | 24 | **0,898** | **16 (66,7 %)** | **0,75** |
| Plaques bien découpées seulement | 20 | 0,966 | 16 (80,0 %) | 0,25 |
| *Rappel : segmentation version 1, avec correction* | 24 | 0,847 | 14 (58,3 %) | 1,12 |

**Causes des 8 échecs :**
- **détection : 0**. Toutes les plaques lisibles sont trouvées. 10 vraies plaques de val ne sont jamais détectées, mais elles sont toutes illisibles (trop petites ou floues), donc hors de cette évaluation.
- **segmentation : 4**, contre 8 avec la version 1. Il reste :
  - le « M » coupé en deux « 1 » (Cars148 : `11H016B550`), que la version 2 ne recolle pas (étape 2e, amélioration 5) ;
  - un morceau en trop sur TN19S4523 (Cars226) ;
  - deux plaques fantaisie ou décorées (P3RVP, la plaque de Virginie 80211N).
- **classification : 4**, contre 2 avec la version 1. Les plaques que la version 2 découpe maintenant correctement révèlent les erreurs du classifieur :
  - un « M » étroit lu « H » sur deux plaques indiennes (`HH15BD8877`, `KA05HG1909`) ;
  - « N » lu « M » et « A » lu « 1 » sur la petite plaque penchée TN21AT8349 ;
  - un « 1 » lu « 7 » (`7CDAF`).

**En résumé :** quand le découpage est bon, la chaîne lit **16 plaques sur 20 parfaitement** (97 % des caractères). Les échecs se partagent maintenant **à égalité entre segmentation et classification**. La prochaine cible est le « M » étroit lu « H ». Les vraies annotations, qui apporteront plus d'exemples de M, devraient aider.

![Plaques réussies](images/provisoire/plaques_reussies.jpg)

![Plaques ratées](images/provisoire/plaques_ratees.jpg)

Les sorties détaillées sont dans `outputs/` :
- `recognize_provisional_results.md` et `.json` : les métriques ;
- `recognize_provisional_plates.csv` : une ligne par plaque, avec la lecture brute, la lecture corrigée et la cause de l'échec ;
- `recognize_provisional_successes.png` et `recognize_provisional_failures.png` : les galeries.

### 4.4 Tout refaire en une commande

```bash
python -m src.run_all --source provisional     # maintenant (résultats PROVISOIRES)
python -m src.run_all --source annotations     # quand plates_sara.csv et plates_marwa.csv seront finis
```

Le script enchaîne :
1. la vérité par plaque : fusion des deux fichiers d'annotation, ou annotations provisoires ;
2. le dataset de caractères ;
3. les classifieurs (4 combinaisons × 3 variantes d'entraînement, choix en validation croisée) ;
4. l'évaluation de la chaîne complète.

Il affiche un résumé à la fin, en environ 15 secondes. Le détecteur et les recadrages des étapes 1 et 2 ne sont pas refaits : ils sont déjà dans `models/yolov8n_plate.pt` et `data/plates/`.
