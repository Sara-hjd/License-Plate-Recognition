# Où en est le projet ? (résumé pour débuter)

> **Important :** les résultats des étapes 3 et 4 ci-dessous sont **PROVISOIRES**. Ils viennent d'annotations automatiques **pas encore relues** par Sara et Marwa. Ils donnent un ordre de grandeur. Les vrais résultats viendront après l'annotation.

## Le projet en une phrase

On donne une photo de voiture, le programme trouve la plaque et écrit son texte, par exemple `MH15BD8877`. Tout tourne sur un ordinateur normal, sans carte graphique.

## Les 4 étapes, et leur état

| Étape | Ce qu'elle fait | État | Résultat |
|---|---|---|---|
| 1. Prétraitement | Met chaque photo en 320x320 sans la déformer | ✅ fini | — |
| 2. Détection + découpage | YOLOv8n trouve la plaque ; on découpe ensuite chaque caractère avec les contours | ✅ fini | YOLO : mAP50 = 0,91. Découpage (version 2) : **86 %** des plaques de référence exactes (72 % en version 1) |
| 3. Reconnaissance des caractères | K-NN et SVM, sur pixels bruts ou HOG | ✅ code fini, ⏳ résultats provisoires | **93,9 %** des caractères de test bien reconnus (SVM + HOG, 147 caractères) |
| 4. Chaîne complète | Photo → texte, avec correction des confusions 8/B, 0/O selon le pays | ✅ code fini, ⏳ résultats provisoires | **16 plaques sur 24** lues sans aucune erreur (67 %), 89,8 % des caractères |
| Annotation des textes | Sara et Marwa lisent et valident chaque plaque | ⏳ **à faire** | — |

## Ce qu'il faut retenir des résultats provisoires

1. **La segmentation s'est nettement améliorée (version 2).** Deux corrections ont été gardées : on écarte la bande bleue européenne et les bords du cadre pris pour des « 1 », et on sépare les caractères collés. Résultats :
   - **86 %** des plaques de référence ont le bon nombre de caractères, contre 72 % avant ;
   - les échecs dus au découpage passent de **8 à 4** sur 24 plaques ;
   - la chaîne complète passe de 84,7 % à **89,8 %** des caractères corrects.
2. **Quatre autres idées ont été testées et écartées**, car elles n'aidaient pas sur nos photos : redresser les plaques penchées, effacer les traits du cadre, recoller un caractère coupé en deux, et lire les plaques sur deux lignes. Les mesures sont dans `docs/explications.md` (étape 2e).
3. **Quand une plaque est bien découpée**, la chaîne lit **16 plaques sur 20 parfaitement** (97 % des caractères).
4. **Les échecs restants** se partagent à égalité entre le découpage et le classifieur. L'erreur de classifieur la plus fréquente : un « M » étroit lu « H ».
5. **La SVM fait mieux que K-NN.** Pixels bruts et HOG se valent : le meilleur des deux change selon les données.
6. **Les caractères synthétiques aident** (+4 points) et permettent de reconnaître un « Q ». **La correction par format** répare les confusions 0/O, 8/B et 1/I des plaques indiennes.

## Les limites (à dire honnêtement à l'oral ou dans le rapport)

- **Les étiquettes provisoires ne sont pas relues** : quelques-unes sont sûrement fausses.
- **Le test est petit** : 116 caractères et 24 plaques. Une seule plaque de plus ou de moins fait varier le pourcentage de 4 points.
- **La décision de garder la correction par format** a été prise en regardant ces mêmes 24 plaques. Le biais est faible, car les règles viennent des formats officiels, mais il faudra le revérifier.
- **10 plaques de val ne sont jamais détectées**, mais elles sont toutes illisibles, même pour un humain.
- **Les caractères synthétiques dépendent des polices** installées sur l'ordinateur. Les scores peuvent varier un peu entre Mac et Windows.
- **Formats corrigés** : seulement l'Inde et le Royaume-Uni. Les plaques américaines ou européennes ne sont pas corrigées.

## Ce qu'il reste à faire, dans l'ordre

1. **Finir l'annotation** (Sara et Marwa) :
   ```bash
   python -m src.annotate --annotateur sara     # ou marwa
   ```
   Pensez à relire toutes les plaques « à vérifier », et en priorité le filtre « Hésitations ».
   Dans l'outil, utilisez aussi le nouveau filtre **« Segmentation améliorée »** : il liste les plaques que vous aviez validées avec un mauvais découpage et que la nouvelle segmentation découpe correctement. En les revalidant, elles serviront à l'apprentissage.
2. **Tout relancer sur les vraies annotations**, avec une seule commande :
   ```bash
   python -m src.run_all --source annotations
   ```
3. **Remplacer les chiffres provisoires** dans `docs/explications.md` (sections 3.12 et 4.3), dans le README et dans ce fichier. Vérifier si le choix du modèle (pixels ou HOG) et l'intérêt de la correction par format se confirment.
4. **(Si on a le temps) Améliorer encore la lecture :**
   - le « M » étroit lu « H » (plus d'exemples de M avec les vraies annotations) ;
   - le « M » coupé en deux et les petits caractères des plaques sur deux lignes (étape 2e : pas de solution simple trouvée).
5. **Préparer la démo** :
   ```bash
   python -m src.recognize --image <photo>
   ```

## Où trouver quoi

| Je veux… | Fichier |
|---|---|
| comprendre une notion (HOG, SVM, validation croisée, distance d'édition…) | `docs/explications.md` |
| savoir pourquoi un choix a été fait | `docs/journal_decisions.md` |
| voir les figures et les tableaux | `outputs/` (après avoir lancé les scripts) et `docs/images/` |
| lancer une commande | `README.md` |
