# Où en est le projet ? (résumé pour débuter)

> **Important :** les résultats des étapes 3 et 4 ci-dessous sont **PROVISOIRES**. Ils viennent d'annotations automatiques **pas encore relues** par Sara et Marwa. Ils donnent un ordre de grandeur. Les vrais résultats viendront après l'annotation.

## Le projet en une phrase

On donne une photo de voiture, le programme trouve la plaque et écrit son texte, par exemple `MH15BD8877`. Tout tourne sur un ordinateur normal, sans carte graphique.

## Les 4 étapes, et leur état

| Étape | Ce qu'elle fait | État | Résultat |
|---|---|---|---|
| 1. Prétraitement | Met chaque photo en 320x320 sans la déformer | ✅ fini | — |
| 2. Détection + découpage | YOLOv8n trouve la plaque ; on découpe ensuite chaque caractère avec les contours | ✅ fini | YOLO : mAP50 = 0,91. Découpage : 72 % des plaques de référence exactes |
| 3. Reconnaissance des caractères | K-NN et SVM, sur pixels bruts ou HOG | ✅ code fini, ⏳ résultats provisoires | **94,8 %** des caractères de test bien reconnus (SVM + pixels) |
| 4. Chaîne complète | Photo → texte, avec correction des confusions 8/B, 0/O selon le pays | ✅ code fini, ⏳ résultats provisoires | **14 plaques sur 24** lues sans aucune erreur (58 %), 84,7 % des caractères |
| Annotation des textes | Sara et Marwa lisent et valident chaque plaque | ⏳ **à faire** | — |

## Ce qu'il faut retenir des résultats provisoires

1. **Le classifieur marche bien.** Quand une plaque est bien découpée, la chaîne lit **14 plaques sur 16 parfaitement**, soit 98 % des caractères.
2. **Le maillon faible est le découpage (segmentation).** Sur les 10 plaques ratées, 8 le sont à cause du découpage :
   - un « M » coupé en deux « 1 » ;
   - la bande bleue européenne prise pour une lettre ;
   - une plaque trop petite ou trop penchée.
3. **La SVM fait mieux que K-NN** : environ 0,90 contre 0,78 à 0,86 en validation croisée.
4. **Les pixels bruts et HOG sont à égalité** avec la SVM. Il faudra regarder de nouveau avec les vraies annotations.
5. **Les caractères synthétiques aident** : +3 à +4 points. C'est aussi le seul moyen de reconnaître un « Q », absent de nos plaques.
6. **La correction par format aide** : elle répare les « 8 » lus « B » sur les plaques indiennes, et fait passer les plaques exactes de 11 à 14 sur 24.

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
2. **Tout relancer sur les vraies annotations**, avec une seule commande :
   ```bash
   python -m src.run_all --source annotations
   ```
3. **Remplacer les chiffres provisoires** dans `docs/explications.md` (sections 3.12 et 4.3), dans le README et dans ce fichier. Vérifier si le choix du modèle (pixels ou HOG) et l'intérêt de la correction par format se confirment.
4. **(Si on a le temps) Améliorer la segmentation**, qui est la principale source d'erreurs :
   - ignorer la bande bleue européenne à gauche de la plaque ;
   - recoller un caractère coupé en deux (deux morceaux fins très proches) ;
   - redresser les plaques penchées avant de découper.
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
