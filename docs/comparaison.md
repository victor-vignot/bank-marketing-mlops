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
