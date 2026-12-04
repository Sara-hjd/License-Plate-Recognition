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

> ⚠️ **Ces chiffres sont optimistes** : 36 images de val ont une copie exacte dans train. Sur les 51 images de val sans copie, on obtient mAP50 = **0,863** et mAP50-95 = **0,434**. Voir la section « Images en double » en fin de document.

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

---

## Étape 2c — Segmentation des caractères

### Ce que fait l'étape

Pour chaque plaque recadrée (`data/plates/all/`, 479 plaques), `src/segment_chars.py` isole chaque caractère et le sauvegarde en noir et blanc dans `data/chars/segmented/<plaque>/00.png, 01.png…`, dans l'ordre de lecture. Ces petites images serviront à entraîner K-NN et SVM (étape 3).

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

**Pourquoi une hauteur fixe ?** Les plaques recadrées vont de 16 à 145 px de haut (42 px en médiane). Les seuils de filtrage (« un caractère fait au moins 15 % de la hauteur ») et la taille du noyau morphologique n'ont de sens que si toutes les plaques sont à la même échelle. On garde les proportions : seule la hauteur est fixée.

**Pourquoi 200 et pas 100 ?** Nous avons mesuré. Le noyau morphologique imposé fait **3x3 pixels**, une taille fixe. À 100 px de haut, l'espace entre deux caractères ne fait parfois que 1 à 2 px : la **fermeture 3x3 colle les caractères voisins** (« 5514 » devient une seule tache), et l'**ouverture efface les traits fins**. À 200 px, ces espaces font 4 à 10 px, et le 3x3 devient un petit nettoyage sans danger.

| Hauteur (adaptatif, bloc = ¼ de la hauteur, C = 10, ouverture/fermeture 3x3) | Plaques avec le bon nombre de caractères | Sans morphologie |
|---|---|---|
| 100 px | 47 % | 79 % |
| 150 px | 63 % | 79 % |
| **200 px** | **77 %** | 79 % |

Sans morphologie, la hauteur ne change rien (79 % partout). C'est bien le noyau 3x3, trop gros pour les petites plaques, qui fait chuter le score à 100 px.

*Exemple chiffré : Cars0 est recadrée en 224x69 px, puis agrandie ×2,9 → 649x200 px.*

L'agrandissement n'ajoute pas de détails réels : il « étire » les pixels existants (interpolation bicubique). Il sert seulement à ce que le noyau 3x3 soit petit par rapport aux caractères.

### 2. Niveaux de gris

On passe de 3 valeurs par pixel (bleu, vert, rouge) à une seule : la **luminosité**, de 0 (noir) à 255 (blanc). La couleur ne sert pas à lire un caractère, seul le contraste compte.

### 3. Binarisation : Otsu ou seuillage adaptatif ?

**Binariser** = décider, pour chaque pixel, s'il appartient à un caractère (blanc, 255) ou au fond (noir, 0). Il faut choisir un **seuil**.

**Otsu (seuil global).** Otsu regarde l'histogramme de tous les niveaux de gris de l'image. Il cherche le seuil qui sépare le mieux deux groupes, les pixels sombres et les pixels clairs, en rendant chaque groupe le plus homogène possible. Il donne **un seul seuil pour toute l'image**.
- *Exemple (Cars0)* : Otsu choisit le seuil **86**.
- Problème : à cause d'une ombre, le fond de la plaque vaut **88** à gauche et **101** à droite. 88 est à 2 niveaux du seuil : avec un peu de bruit, une partie du fond de gauche bascule du côté des caractères.

**Seuillage adaptatif (seuil local).** Pour chaque pixel, on calcule la **moyenne de ses voisins** dans un carré de 51x51 px (pondérée, les voisins proches comptent plus). Le pixel est un caractère s'il est plus sombre que cette moyenne locale moins C = 10. Chaque zone a donc **son propre seuil**, ce qui gère naturellement les ombres et les reflets.
- *Exemple (Cars0)* :
  - un pixel du « K » vaut **7**, la moyenne autour de lui **52,3**, donc le seuil est 52,3 − 10 = 42,3. Comme 7 < 42,3, c'est un **caractère** (blanc) ;
  - un pixel du fond vaut **113**, la moyenne autour **96,2**, donc le seuil est 86,2. Comme 113 > 86,2, c'est du **fond** (noir).
- **Taille du bloc (51)** : environ ¼ de la hauteur de la plaque. Il doit être plus grand qu'un trait de caractère, sinon l'intérieur d'un trait épais est comparé à lui-même et devient « fond ».
- **C (10)** : la marge demandée. Avec un C trop petit, le moindre grain de bruit devient blanc ; avec un C trop grand, les caractères pâles disparaissent.

**Comment on a choisi : avec des mesures.** Le dataset ne dit pas combien de caractères contient chaque plaque. Nous avons donc **lu à la main 43 plaques** tirées au hasard (`annotations/plates_reference_sample.csv` : texte, nombre de caractères, polarité, pays ; les doublons et les plaques illisibles sont exclus). Pour chaque réglage, on compte les plaques où la segmentation trouve **exactement** le bon nombre de caractères. 66 réglages ont été testés (`python -m src.segment_chars --compare`) :

| Méthode (200 px, ouverture/fermeture 3x3) | Nombre exact | À ±1 près | Erreur moyenne | Polarité correcte |
|---|---|---|---|---|
| Otsu (meilleur réglage) | 63 % | 67 % | 1,7 caractère | 95 % |
| **Adaptatif, bloc 51, C = 10 (retenu)** | **77 %** | **91 %** | **0,5 caractère** | **100 %** |

L'adaptatif l'emporte nettement. Otsu « rate » en moyenne 1,7 caractère par plaque : sur les plaques avec ombre ou reflet, des caractères entiers se fondent dans le fond.

> Limite de la mesure : 43 plaques, c'est peu. Une différence d'une seule plaque fait varier le score de 2,3 points. Seuls les écarts nets (comme 77 % contre 63 %) sont fiables.

### 4. Caractères clairs ou sombres : la polarité

Les caractères doivent **toujours finir en blanc**, car c'est ce que `findContours` cherche. Or certaines plaques ont des caractères sombres sur fond clair (environ 86 %), d'autres l'inverse (plaques noires, rouges ou vertes).

**Notre méthode : essayer les deux et garder celle qui donne le plus de caractères plausibles.**
- Hypothèse « caractères sombres » : on binarise l'image telle quelle.
- Hypothèse « caractères clairs » : on binarise l'image **inversée** (255 − gris), où les caractères clairs deviennent sombres.

*Exemple (Cars0)* : l'hypothèse « sombres » donne **10** caractères plausibles, l'hypothèse « claires » seulement **2**. On garde « sombres ».

Sur les 43 plaques de référence, la polarité est juste **dans 100 % des cas**, y compris pour PEN 15 (blanc sur noir) et MH 01 DB 0001 (blanc sur vert). Sur les 479 plaques : 389 « sombres sur clair » et 90 « claires sur sombre ».

### 5. Ouverture et fermeture 3x3 sur l'image binaire

Rappel (étape 1.3) : l'**ouverture** supprime les petites taches blanches, et la **fermeture** rebouche les petits trous et les petites coupures dans les caractères.

*Avant/après sur Cars0* (`outputs/segmentation_steps_Cars0_0.png`) :

| Image | Nombre de taches blanches |
|---|---|
| Binaire brute | 59 |
| Après ouverture 3x3 | 45 (14 grains de bruit supprimés) |
| Après fermeture 3x3 | 35 (morceaux recollés) |

**Mesure honnête :** à 200 px, la morphologie ne change presque pas le nombre de caractères trouvés (77 % avec, 79 % sans, soit une seule plaque d'écart sur 43). Elle produit des caractères plus propres. À 100 px, elle était **nuisible** (47 % contre 79 %). C'est pour ça que la hauteur de 200 px et le noyau 3x3 vont ensemble.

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

*Exemple chiffré (Cars0, plaque de 649x200 px) : 35 contours, dont 10 gardés.*
- Le **« K »** : boîte de 43x85 px. Hauteur 85/200 = **0,42** ✓, largeur/hauteur 43/85 = **0,51** ✓, aire 43×85/(649×200) = **2,8 %** ✓. **Gardé.**
- Le **cadre** : boîte de 605x180 px. Hauteur 180/200 = **0,90** > 0,80 ✗. **Rejeté.**
- Un **grain** de 6x6 px : hauteur 6/200 = **0,03** < 0,15 ✗. **Rejeté.**
- Au total : 24 contours trop petits, 1 trop grand, et **10 caractères gardés**.

*Sur les 479 plaques*, les rejets se répartissent ainsi : 8 912 trop petits, 609 touchant le bord, 316 mauvais ratio, 233 hauteurs incohérentes, 117 trop grands, 14 aire. La règle d'aire ne sert presque jamais : les règles de hauteur et de ratio font déjà le travail.

**Ce qu'on a essayé et abandonné :** découper les taches trop larges (caractères collés) à l'endroit où il y a le moins de pixels blancs en colonne (« projection verticale »). Mesuré sur la référence : **pas de gain** (67 % contre 70 %), car on découpait aussi des taches qui n'étaient pas des caractères. On a gardé le code simple.

### 7. Tri dans l'ordre de lecture

On trie les caractères par **x** croissant, de gauche à droite. Pour les plaques sur **2 lignes**, on regroupe d'abord les caractères par ligne : si le centre vertical d'un caractère est plus bas que celui de la ligne courante de plus de 0,6 × la hauteur d'un caractère, il commence une nouvelle ligne. On lit ensuite la ligne du haut puis celle du bas. Résultat : le bon nombre de lignes pour **40 plaques de référence sur 43**.

### Comment lire les résultats

**Distribution du nombre de caractères** (`outputs/segmentation_count_hist.png`, 479 plaques) :
- **78 %** des plaques ont entre 4 et 10 caractères, avec les deux pics à 7 (UK) et 10 (Inde) ;
- **21 %** en ont moins de 4. Ce sont surtout les petites plaques : leur recadrage fait 30 px de haut en médiane (contre 44 px pour les autres), et la moitié font moins de 30 px. Une plaque de 20 px de haut agrandie à 200 px reste floue ;
- 9 plaques (2 %) n'ont aucun caractère trouvé, et 5 en ont plus de 10 (bruit).

**Sur la référence (43 plaques)** : 33 avec exactement le bon nombre (77 %), 39 à ±1 près (91 %).

**`outputs/segmentation_success.png`** : pour chaque plaque, l'image avec les boîtes, l'image binaire et les caractères extraits dans l'ordre.

> ⚠️ « Bon nombre » ne veut pas dire « chaque caractère parfait ». Sur BYHM136, le compte est juste (7) mais le « M » est coupé en deux morceaux, et un morceau de « H » compense. L'outil d'annotation devra donc **montrer chaque caractère** à côté de son label pour validation.

**`outputs/segmentation_failures.png`** : les 10 échecs de la référence ont trois causes.

| Cause | Plaques | Ce qui se passe |
|---|---|---|
| **Bord ou bande de pays pris pour un caractère** | Cars34, Cars197, Cars324, Cars386 | Une fine bande verticale (bord rouge, bande bleue « GB »/« DK ») ressemble à un « I » ou un « 1 ». Il y a **1 caractère en trop**. |
| **Plaque sur 2 lignes de tailles différentes** | Cars46, Cars63, Cars99 | « MH14 / GN » en petit à côté de « 9239 » en grand : la règle « hauteur proche des autres » rejette l'une des deux tailles. |
| **Caractères cassés ou collés** (flou, basse résolution) | Cars41, Cars148, Cars249 | Une lettre floue se coupe en deux (le « M » de MH01BB550), ou deux caractères se touchent (« 42 » sur KA42N0852). |

**Pour la suite (annotation semi-automatique)** : on ne donnera un label automatique que si le nombre de caractères trouvés est **égal** à la longueur du texte saisi. D'après la référence, ce sera le cas d'environ 3 plaques lisibles sur 4. Les autres seront corrigées à la main ou ignorées.

---

## ⚠️ Point d'attention : images en double dans le dataset

En cherchant les types de plaques, nous avons remarqué des plaques identiques. Vérification (empreinte md5 de chaque fichier) : **131 images sont des copies exactes** d'autres images. Il y a seulement **environ 297 images vraiment différentes** sur 433.

**Pourquoi c'est un problème.** Le découpage train/val a été fait au hasard, image par image. Des copies se retrouvent donc des deux côtés : **36 images de val sur 87 ont une jumelle dans train**. Pour ces images, le modèle « connaît la réponse », ce qui gonfle les métriques. C'est une **fuite de données** (*data leakage*).

| Évaluation du détecteur | mAP50 | mAP50-95 |
|---|---|---|
| Val complet (87 images, chiffre annoncé à l'étape 2a) | 0,913 | 0,506 |
| Seulement les 51 images val **sans** jumelle dans train (**chiffre honnête**) | **0,863** | **0,434** |
| Seulement les 36 images val **avec** jumelle | 1,000 | 0,619 |

**Correction à faire** : refaire le découpage train/val **par groupe de doublons** (toutes les copies d'une image du même côté), puis réentraîner YOLO (environ 10 min). Il faudra faire de même pour les caractères à l'étape 3 : deux copies d'une même plaque ne doivent pas se retrouver l'une en entraînement et l'autre en test.
