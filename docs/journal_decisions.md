# Journal des décisions

Chaque entrée indique **ce qui a été décidé**, **pourquoi**, et **les autres options** envisagées. Les décisions des étapes 3 et 4 ont été prises pendant que l'annotation n'était pas finie ; elles sont à revoir ensemble quand les vraies annotations seront disponibles.

---

## A. Annotations provisoires

### A1. Utiliser des annotations provisoires plutôt qu'attendre
- **Décision :** les étapes 3 et 4 sont développées et évaluées sur `annotations/plates_provisional.csv`, construit par `python -m src.provisional_annotations`. Toutes les sorties portent la mention « PROVISOIRE — annotations non relues ».
- **Pourquoi :** le code peut être écrit, testé et réglé en parallèle de l'annotation ; il suffira ensuite de relancer `python -m src.run_all --source annotations`.
- **Autres options :** attendre la fin de l'annotation (on aurait perdu du temps) ; utiliser uniquement les 43 plaques de référence (beaucoup trop peu : 36 caractères de test).

### A2. Ne jamais toucher aux fichiers d'annotation personnels
- **Décision :** le fichier provisoire est **séparé**. `plates_sara.csv` et `plates_marwa.csv` sont seulement **lus**, et seulement s'ils existent : leurs statuts terminés sont prioritaires.
- **Pourquoi :** c'est votre travail. Une écriture automatique pourrait écraser une relecture.

### A3. Quelles lectures garder
- **Décision :** ordre de priorité :
  1. les statuts terminés par Sara ou Marwa ;
  2. les propositions de lecture **sans hésitation** ;
  3. les lectures de référence, seulement pour les pays à format officiel (Inde, Royaume-Uni, Canada, Pays-Bas, Singapour, Danemark).

  Le texte d'une plaque est recopié sur ses copies.
- **Ce qui est exclu, et pourquoi :**
  - **hésitations** (112 plaques). Une proposition contient une hésitation quand sa note dit « à vérifier », « peut-être », « B ou 8 ? », « coupé »… Une étiquette douteuse apprend une erreur au classifieur et fausse le test.
  - **illisibles** (63), **hors latin** (10), **pas une plaque** (19) : il n'y a pas de texte à apprendre.
  - **fantaisie stylisées** (7) : PRENUP (symbole), KLBOSS (lettre masquée), MH31EARSS et MH04CM4141 (police décorative), ROY9 (×2), PETES et DRUNK (trop petits). Les 14 fantaisie **parfaitement lisibles** sont gardées : ce sont de vrais caractères utiles.
  - **une référence** : IM4U555, à cause d'une hésitation I/1.
- **Résultat :** 107 plaques gardées. Avec la segmentation version 1, 65 étaient bien découpées (475 caractères) ; avec la version 2 (section D), c'est 78 (572 caractères).
- **Autres options :** tout garder, hésitations comprises. On aurait eu plus d'exemples, mais des étiquettes fausses et un test peu fiable.

### A4. Limite assumée
- Les étiquettes provisoires n'ont pas été relues. En construisant le dataset, on a vu quelques erreurs probables : un « 9 » cassé, un « 4 » fin, un « M » coupé, un « N » cassé. Ce sont des découpages acceptés par erreur. Ce bruit est **laissé tel quel**, pour ne pas corriger à la main ce que la relecture humaine doit trancher.

---

## B. Étape 3 — Classifieur de caractères

### B1. Taille 20x20 (et non 28x28)
- **Pourquoi :** dans les photos d'origine, les caractères font **14 px de haut en médiane**, et 72 % font moins de 20 px. Passer à 28x28 n'ajouterait que des pixels inventés par l'agrandissement, pour 784 dimensions au lieu de 400.
- **Autre option :** 28x28 (format MNIST). Elle reste testable avec `--size 28`.

### B2. Découpage train/test = découpage du détecteur, par groupes de copies
- **Pourquoi :**
  - pas de fuite : une photo et ses copies sont toujours du même côté ;
  - les photos de test de l'étape 4 n'ont été vues ni par YOLO ni par le classifieur.
- **Autre option :** un découpage aléatoire des caractères. Il aurait été trop optimiste : des caractères quasi jumeaux de la même photo se seraient retrouvés en train et en test.

### B3. Copies exclues du dataset de caractères
- **Pourquoi :** une copie a exactement les mêmes pixels que l'original. Elle donnerait plus de poids à certaines photos sans rien apporter de nouveau.

### B4. Classes rares et absentes : augmentation + caractères synthétiques, sur le train uniquement
- **Constat :** 21 classes sur 36 ont moins de 10 exemples d'entraînement, et Q est absent.
- **Décision :**
  - on complète chaque classe à **40 exemples** par augmentation : rotation ±7°, échelle 0,9–1,1, décalage ±1 px, trait épaissi ou aminci ;
  - on ajoute **20 caractères synthétiques par classe**, dessinés avec des polices proches des plaques : DIN Condensed/Alternate, Arial Narrow, Arial Bold, Tahoma Bold. Les polices d'OpenCV ne servent qu'en dernier recours, car l'une d'elles barre le zéro.
- **Pourquoi :** l'augmentation imite les variations réelles (plaque penchée, découpage décalé, épaisseur du trait). Les synthétiques sont le seul moyen d'avoir des Q, et ils donnent des formes « propres » aux lettres rares.
- **Garde-fous :**
  - le test et chaque pli de validation ne contiennent que de vrais caractères ;
  - une variante augmentée suit la photo de son original dans les plis ;
  - la variante finale (vrais seuls / + augmentation / + augmentation + synthétiques) est choisie sur la **validation croisée**.
- **Autres options :**
  - regrouper O/0/Q : on perd l'information, alors que la correction par format sait trancher ;
  - pondérer les classes : cela ne crée aucun nouvel exemple ;
  - ne rien faire : Q resterait impossible à reconnaître.
- **À savoir :** les polices disponibles diffèrent entre Mac et Windows (Bahnschrift, Arial Narrow… sous Windows). Les synthétiques, donc les scores, peuvent varier légèrement d'un ordinateur à l'autre.

### B5. Mise à l'échelle : K-NN sans, SVM avec StandardScaler
- **Pourquoi :** les pixels sont déjà dans [0, 1] et HOG est normalisé par blocs, ce qui suffit pour les distances de K-NN. La SVM, elle, a besoin de données centrées et réduites, car C et gamma dépendent de l'échelle.

### B6. Grilles d'hyperparamètres
- **K-NN :** k ∈ {1, 3, 5, 7, 9} × poids uniformes ou par la distance.
- **SVM :** noyau linéaire avec C ∈ {0,01 ; 0,1 ; 1 ; 10}, ou noyau rbf avec C ∈ {1, 10, 100} × gamma ∈ {scale ; 0,0003 ; 0,001 ; 0,003 ; 0,01}.
- **Pourquoi :** ce sont les plages classiques. Tout s'entraîne en moins de 15 secondes sur CPU.

### B7. Choix du modèle final sur la validation croisée, jamais sur le test
- **Résultat provisoire, segmentation version 1 :** SVM + pixels bruts + augmentation + synthétiques (CV 0,900, test 0,948). SVM + HOG était à égalité en validation croisée (0,894) et meilleure sur le test (0,974). On a pourtant gardé la règle : **le test ne sert pas à choisir**.
- **Avec la segmentation version 2 :** le choix s'est inversé. SVM + HOG obtient 0,894 en CV et 0,939 au test, contre 0,870 pour SVM + pixels. Les écarts restent inférieurs à l'écart-type : pixels et HOG se valent, et le modèle choisi peut encore changer avec les vraies annotations. C'est attendu, et sans conséquence, puisque le choix est automatique.

---

## C. Étape 4 — Chaîne complète

### C1. Correction par format de pays : activée par défaut
- **Décision :** formats indien (`LL D{1,2} L{0,3} DDDD`, avec un code d'État valide) et britannique (`LLDDLLL`). La correction ne s'applique que si **au plus 2 positions** ont le mauvais type, seulement vers un **sosie** (0↔O/D/Q, 1↔I/L/J/T, 8↔B, 5↔S, 2↔Z, 6↔G, 4↔A, 7↔T), et jamais en cas d'égalité entre deux corrections. Parmi les sosies, on prend celui auquel le classifieur donne le meilleur score.
- **Mesure (segmentation version 1) :**
  - sans correction : 11 plaques exactes sur 24 ;
  - avec correction : 14 sur 24 ;
  - précision par caractère : 0,835 → 0,847 ;
  - 5 corrections appliquées : 3 utiles, 1 neutre, 1 nuisible (sur une plaque déjà mal découpée).
- **Mesure (segmentation version 2) :** 14 → 16 plaques exactes ; précision par caractère 0,875 → 0,898 ; 3 corrections appliquées, toutes utiles. La décision est confirmée.
- **Pourquoi la règle des sosies :** la première version, sans elle, transformait un J en 2 ou un 9 en D sur des plaques mal découpées.
- **Biais :** la décision de garder la correction a été prise en regardant ces mêmes 24 plaques. Les règles reposent sur les formats officiels et non sur ces plaques, mais il faudra **revérifier avec les vraies annotations**.
- **Autres options :**
  - une table fixe (B → 8 toujours) : moins bonne que le score du classifieur quand il y a plusieurs sosies (0 → O ou D ou Q) ;
  - plus de pays (États-Unis, UE) : leurs formats sont trop variés (chaque État américain a le sien) et risqueraient de « corriger » des plaques justes.

### C2. Unité d'évaluation : la plaque de val au texte connu, copies exclues
- **Pourquoi :**
  - les photos de val sont nouvelles pour YOLO et pour le classifieur ;
  - exclure les copies évite de compter deux fois la même photo.
- **Autre option :** compter les copies, 43 plaques au lieu de 24. On aurait eu plus de lignes, mais pas plus d'information.

### C3. Les 10 vraies plaques de val jamais détectées sont hors des métriques de texte
- **Pourquoi :** elles sont toutes illisibles, même pour un humain (vérifié une par une ; seule Cars384 se lirait `DX103`, avec un doute O/0). Il n'y a pas de texte de vérité possible. Elles sont **comptées à part** dans les résultats (« vraies plaques de val jamais détectées : 10 »).

### C4. Cause d'échec : détection → segmentation → classification
- **Règle :**
  - pas de détection qui recouvre la plaque annotée (IoU ≥ 0,5) : **détection** ;
  - nombre de caractères découpés différent de la vérité, ou découpage refusé à l'annotation : **segmentation** ;
  - sinon : **classification**.
- **Pourquoi :** c'est l'ordre de la chaîne. Une erreur en amont rend inutile le diagnostic en aval.

### C5. Démo : image enregistrée + fenêtre matplotlib
- **Pourquoi :** matplotlib s'ouvre de la même façon sur Mac et sur Windows. L'image est toujours enregistrée dans `outputs/`, même avec `--no-show`. Les petites photos sont agrandies à 900 px de large pour que le texte reste lisible.

### C6. Un script unique : `python -m src.run_all --source annotations|provisional`
- **Pourquoi :** une seule commande refait les étapes 3 et 4. Le détecteur et les recadrages des étapes 1 et 2 ne sont pas refaits : ils ne dépendent pas des annotations de texte, et réentraîner YOLO sur CPU est long sans rien changer.
- Avec `--source annotations` et sans fichier d'annotation, le script s'arrête avec un message clair au lieu de produire des résultats vides.

---

## D. Segmentation version 2

### D1. Méthode : une amélioration à la fois, trois mesures
- **Décision :** chaque amélioration est une option (`SegOptions` dans `src/segment_chars.py`). Elle est mesurée seule puis combinée, de trois façons :
  - le nombre exact de caractères sur la référence (43 plaques) ;
  - le même compte sur les plaques provisoires valides (107 plaques, qui n'ont pas servi à régler la segmentation) ;
  - la chaîne complète provisoire (24 plaques de val), réentraînée, puis avec le classifieur de la version 1 fixé pour isoler l'effet du découpage.
- **Règle de choix :** on ne garde une amélioration que si elle aide sur les comptes **et** sur la précision par caractère de la chaîne. Le nombre de plaques exactes (sur 24) bouge d'une plaque d'un entraînement à l'autre : il n'est pas utilisé seul.
- **Commande :** `python -m src.segment_chars --ablation` refait le tableau.

### D2. Retenu : écarter les bords pris pour des « 1 »
- **Mesure :** référence 31 → 36 (aucune perdue) ; provisoires 65 → 75 (+11, −1) ; précision par caractère de la chaîne 0,847 → 0,881.
- **Règle :** au plus 2 boîtes retirées à chaque extrémité. Une boîte est retirée :
  - si elle est beaucoup plus colorée que les caractères (+60 de saturation : bande bleue, cadre rouge) ;
  - ou si c'est une barre fine (largeur < 0,45 × hauteur) **isolée** (écart > 2 × l'écart habituel) **et** soit mal alignée (> 15 % par rapport à la droite des autres caractères), soit plus fine que leur trait.
- **Pourquoi plusieurs indices ensemble :** chacun pris seul retirait de vrais caractères. Le « 1 » final de VHB431 est isolé, et le « N » de NL60LXB aussi. Ils sont gardés, car alignés et de trait normal.
- **Autres options :** une règle sur la couleur seule (rate les bords noirs du cadre) ; supprimer toute barre en bout de plaque (supprimerait les vrais « 1 » et « I »).

### D3. Retenu : séparer les caractères collés
- **Mesure :** seule, référence +1 et provisoires +3, sans aucune perte. Combinée aux bords, c'est la meilleure précision par caractère (0,898 réentraînée, 0,892 avec le classifieur fixé). Elle fait passer les échecs de segmentation de 5 à 4.
- **Règle :** une tache de la bonne hauteur et ≥ 1,6 × la largeur normale est coupée en 2, puis 3 ou 4 morceaux, seulement si chaque coupe tombe dans un creux de la projection verticale (< 35 % de l'encre d'une colonne normale). Il faut au moins 3 caractères pour estimer la largeur normale.
- **Pourquoi les creux :** la première version, avec un découpage régulier, coupait « HM » en 3 et découpait le cadre de « V·8 » (+5/−3). Avec les creux, c'est +3/−0.

### D4. Non retenus
- **Redressement des plaques penchées :** l'angle est bien estimé (moins de 1° résiduel), mais cela n'ajoute aucune plaque au bon compte et fait baisser la précision par caractère (0,898 → 0,875 réentraînée, 0,892 → 0,864 avec le classifieur fixé). Nos plaques penchées échouent surtout parce que leurs caractères sont collés ou trop petits. La rotation abîme un peu les caractères droits.
- **Effacer les longs traits du cadre :** nuisible (référence 31 → 27, provisoires −17), car cela coupe des morceaux de caractères.
- **Recoller un caractère coupé en deux :** sur nos données, le « M » coupé de MH01BB550 et le vrai « 11 » de AFR2011 ont la même largeur réunie (1,38 contre 1,30) et le même écart. La présence d'encre entre les morceaux n'est pas fiable non plus. Avec seulement 2 cas sur 150 plaques, une règle ferait plus de mal que de bien.
- **Plaques sur deux lignes :** la cohérence des hauteurs ligne par ligne est sans effet. Abaisser la hauteur minimale à 10 % fait perdre 1 à 3 plaques. Les petits caractères de la ligne du haut sont sous le seuil, et certaines mises en page mélangent les lignes. Ce n'est pas faisable simplement : on s'arrête là.
- Ces options restent dans le code, **désactivées**, pour pouvoir refaire la comparaison.

### D5. Compatibilité avec les annotations déjà faites : version enregistrée
- **Constat :**
  - 77 recadrages sur 477 changent de nombre de caractères, et aucun ne garde le même nombre avec des boîtes différentes ;
  - parmi les plaques dont on a une lecture, **8 recadrages (4 plaques : 9214, MCB025, POOSILVR, P018299)** avaient le bon compte en version 1 et ne l'ont plus. Dans les 4 cas, le compte était juste **par chance**, avec des boîtes fausses : les règles d'annotation demandaient de les refuser ;
  - 33 recadrages font le chemin inverse.
- **Décision :** une colonne `segmentation` (la version affichée) est ajoutée dans les fichiers d'annotation. `build_char_dataset` redécoupe chaque plaque avec **sa** version, et une ligne sans colonne vaut version 1.
  - Ainsi, **aucune plaque déjà annotée n'est écartée**, et ses caractères sont identiques au pixel près, ce qui a été vérifié par un test sur un fichier simulé.
  - L'outil montre une plaque déjà validée avec la segmentation de sa validation.
  - Un filtre « Segmentation améliorée » propose de revalider les plaques mal découpées en version 1 que la version 2 découpe au bon nombre.
- **Autres options :**
  - tout redécouper en version 2 : on perdrait les plaques dont le compte change, avec un risque de lettres décalées ;
  - obliger à réannoter : du travail inutile pour toutes les plaques dont le découpage ne change pas.

### D6. Correction de reproductibilité de l'augmentation
- **Constat :** une même configuration donnait 16 ou 17 plaques exactes selon l'ordre d'exécution des scripts. Importer ultralytics change le nombre de threads d'OpenCV, et la rotation et le redimensionnement d'OpenCV ne donnent pas exactement les mêmes pixels selon ce réglage.
- **Décision :** l'augmentation et les synthétiques s'exécutent avec OpenCV sur un thread fixe (`single_thread_opencv`). Le résultat est maintenant identique dans tous les cas, ce qui a été vérifié.
- **Conséquence :** les comparaisons de la section D ont été refaites après cette correction, chaque configuration dans son propre processus.

---

## E. Rappel des décisions antérieures (déjà validées ensemble)

- **Prétraitement :** 320x320 en letterbox (sans déformer la plaque) ; ouverture/fermeture testées puis désactivées pour YOLO (noyau 1).
- **Détecteur :** YOLOv8n sur CPU, entraîné sur un découpage **par groupes de copies** (md5 + dHash). mAP50 = 0,908 sur 60 photos uniques de val.
- **Recadrage :** marge de 25 % de la hauteur de la plaque de chaque côté.
- **Segmentation :**
  - plaque agrandie à 200 px de haut ;
  - seuillage adaptatif (bloc 51, C = 10), les deux polarités sont essayées ;
  - filtrage des contours ;
  - tri en lignes par chevauchement vertical.

  Résultat : 72 % de découpages exacts sur les 43 plaques de référence en version 1, 86 % en version 2 (section D).
- **Annotation :** outil Streamlit à deux annotatrices, règles strictes (refuser une plaque si un caractère est mal découpé). Les propositions de lecture sont **toujours « à vérifier »**, jamais validées automatiquement.
