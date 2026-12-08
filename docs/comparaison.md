# Comparaison des modèles — séance 3

## 1. PR AUC en validation croisée (train, 3 plis)

| PR AUC (CV) | standard | robust | minmax |
|---|---|---|---|
| logreg | 0.390 | 0.390 | 0.390 |
| hgb | 0.428 | 0.428 | 0.428 |
| rf | 0.418 | 0.417 | 0.418 |
| knn | 0.332 | 0.317 | 0.345 |

Meilleur réglage de chaque modèle (le même pour les trois normalisations) :

- **logreg** : `C = 1.0`
- **hgb** : `learning_rate = 0.05`, `max_depth = None`
- **rf** : `max_depth = None`, `min_samples_leaf = 5`
- **knn** : `n_neighbors = 100`

**Écart avec les contrôles du sujet.** Nos features contiennent une colonne de plus que celles du sujet : `a_un_credit`, ajoutée en séance 2. On a donc 20 colonnes d'entrée au lieu de 19, et 47 colonnes après préparation au lieu de 46. Les PR AUC bougent un peu (hgb 0.428 au lieu de 0.430, knn robust choisit k = 100 au lieu de 50). On a vérifié en relançant sans `a_un_credit` : on retrouve exactement les chiffres du sujet (hgb 0.430, knn 0.337 / 0.317 k=50 / 0.351). Le code est donc correct, et l'écart vient bien de cette colonne.

## 2. Questions

**1. Quel modèle la normalisation ne change-t-elle pas ? Lequel change-t-elle le plus ? Pourquoi ?**
Les arbres (hgb et rf) ne bougent pas. Un arbre coupe une colonne avec un seuil (`age < 40`), et une normalisation ne change pas l'ordre des valeurs : le même découpage existe avant et après, seule la valeur du seuil change. L'écart de 0.001 sur rf vient d'arrondis et d'égalités entre seuils, pas du modèle. logreg ne bouge pas non plus ici : ses poids compensent l'échelle (un poids × 10 annule une colonne ÷ 10). La régularisation pénalise la taille des poids et pourrait créer de petits écarts, mais ils sont invisibles ici (0.390 partout). knn change le plus (0.317 → 0.345). Il compare les clients par distance euclidienne, donc une colonne aux grandes valeurs domine toutes les autres.

**2. Pourquoi knn est-il le moins bon avec RobustScaler ?**
Sur le train, `pdays` vaut -1 pour plus de 75 % des clients (médiane, 1er et 3e quartile = -1, max = 871). L'écart interquartile vaut 0, et RobustScaler remplace alors l'échelle par 1 : `pdays` n'est pas réduit et va de 0 à 872. C'est pareil pour `previous` (quartiles à 0). Ces colonnes écrasent toutes les autres dans la distance, et knn compare presque uniquement le passé des contacts.

**3. En standard, le meilleur k est 100, le bord de la grille. Que faire ?**
L'optimum est peut-être au-delà de 100. Il faut élargir la grille vers le haut (150, 200, 300) et relancer, jusqu'à ce que le meilleur k soit à l'intérieur de la grille et non sur un bord.

**4. Pourquoi chercher sur le train seulement ?**
Choisir les hyperparamètres, c'est déjà apprendre. Si on les choisit sur la validation, elle ne sert plus à choisir le seuil et le modèle de façon honnête. Si on les choisit sur le test, le score annoncé est optimiste, car le modèle a été réglé pour ces clients-là. La validation croisée sur le train suffit pour régler, et la validation puis le test restent des données jamais vues.

## 3. Suivi MLflow : les 4 modèles (normalisation standard)

Runs triés par `cout_val` (expérience `bank-marketing`) :

| Run | seuil | cv_pr_auc | cout_val | cout_test | pr_auc (test) |
|---|---|---|---|---|---|
| hgb-standard | 0.10 | 0.428 | **28 395 €** | 28 650 € | 0.453 |
| rf-standard | 0.15 | 0.418 | 29 685 € | 29 890 € | 0.445 |
| logreg-standard | 0.10 | 0.390 | 32 185 € | 31 330 € | 0.407 |
| knn-standard | 0.10 | 0.332 | 32 620 € | 33 120 € | 0.359 |

Comme pour la partie 1, les coûts diffèrent un peu de ceux du sujet (hgb 28 800 €, rf 29 655 €, etc.), à cause de la colonne `a_un_credit`.

**1. Quel modèle choisit-on, et pourquoi ?**
**hgb**, au seuil 0,10. C'est la campagne la moins chère en validation : 28 395 €, soit 1 290 € de moins que rf, le 2e. Pour comparer, appeler les 9 042 clients de la validation coûterait 45 210 €, et n'appeler personne coûterait 1 058 × 50 = 52 900 €. hgb a aussi la meilleure PR AUC en validation croisée (0.428), donc le classement par coût et le classement par PR AUC sont d'accord. Le seuil est bas (0,10) parce qu'un client manqué coûte 10 fois plus cher qu'un appel : mieux vaut appeler large.

**2. Pourquoi choisir sur cout_val et pas sur cout_test ?**
Le test sert à **annoncer** le coût réel d'un modèle déjà choisi, sur des clients qu'il n'a jamais vus. Si on choisit le modèle (ou le seuil) d'après le test, on a utilisé le test pour décider, et le coût annoncé devient optimiste. Il n'existe plus de données neuves pour l'estimer honnêtement. Ici, cout_test (28 650 €) est proche de cout_val (28 395 €), ce qui confirme que le choix fait en validation se généralise.

## 4. Registre de modèles (séance 4)

Les 4 modèles sont inscrits sous le nom `bank-marketing` (versions 1 à 4 : logreg, hgb, rf, knn). `promote.py` les trie par `cout_val` :

- **@champion** : version 2, hgb (28 395 €)
- **@challenger** : version 3, rf (29 685 €)

Le champion chargé depuis le registre donne une probabilité de 0.033 pour le 1er client du fichier. Le sujet attend 0.034 : l'écart vient encore de `a_un_credit`, comme dans les parties précédentes.

**1. Pourquoi l'API de la séance 5 chargera-t-elle `@champion`, et non `version 2` ?**
Une version est figée : `version 2` désignera toujours ce hgb-là. Si on écrivait `version 2` dans l'API, changer de modèle en production obligerait à modifier le code de l'API et à la redéployer. `@champion` est une étiquette qu'on déplace dans le registre (avec `promote.py`). L'API charge toujours `models:/bank-marketing@champion` sans changer une ligne, et revenir en arrière consiste simplement à remettre l'étiquette sur l'ancienne version.

**2. Pourquoi le challenger doit-il être un autre type de modèle ?**
Le challenger sert de solution de secours et de point de comparaison. Si c'était un 2e hgb, il aurait les mêmes faiblesses que le champion : il se tromperait sur les mêmes clients et se dégraderait de la même façon si les données changent. Un autre type de modèle (ici rf) apprend différemment, ce qui en fait un vrai plan B et une comparaison utile.
