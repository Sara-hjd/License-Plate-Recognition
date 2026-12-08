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

**Sur la référence (43 plaques)** : 31 avec exactement le bon nombre (72 %), 37 à ±1 près (86 %). Avec les recadrages du premier détecteur, c'était 33 (77 %) : la segmentation est sensible au cadrage exact de la plaque.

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
