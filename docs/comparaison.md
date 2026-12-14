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

## 5. Dérive et réentraînement continu (séance 4)

`bank-full.csv` est rangé par date. Les 30 000 premiers clients forment l'historique, et les 15 211 suivants arrivent en 3 lots.

| Lot | PSI age | PSI balance | PSI campaign | Verdict |
|---|---|---|---|---|
| lot_1 | 0.083 | 0.066 | 0.077 | pas de dérive |
| lot_2 | 0.116 | 0.031 | 0.056 | pas de dérive |
| lot_3 | 0.346 | 0.353 | 0.281 | **DÉRIVE** |

Réentraînement après lot_3 : ancien modèle 43 100 €, nouveau modèle 17 140 €. Le nouveau devient donc **@champion** (version 5). Le sujet attend 44 450 € et 17 625 € : notre pipeline a une colonne de plus (`a_un_credit`), mais le nouveau modèle gagne de la même façon.

**1. Le PSI de month dépasse 10 sur chaque lot. Pourquoi l'exclure ?**
Chaque lot ne couvre que quelques mois : lot_1 va de février à mai, et lot_2 tient presque entièrement sur mai et juin. L'historique, lui, couvre toutes les saisons. Le PSI de `month` serait donc énorme à chaque lot, même si les clients n'ont pas changé : il mesure le calendrier, pas une dérive. Si on le gardait, l'alarme sonnerait en permanence, et on ne pourrait plus la croire.

**2. Le contrat refuse-t-il lot_3 ? Erreur ou dérive ?**
Notre contrat de la séance 2 accepte lot_3, parce qu'il autorise un âge de 18 à 100 ans. Le contrat du cours est sans doute plus strict sur l'âge : c'est la seule différence visible, et c'est cette règle qui refuse lot_3. Dans l'historique, l'âge maximum est 83 ans, alors que lot_3 contient des clients jusqu'à 95 ans, dont 5 de plus de 90 ans. Il ne s'agit pas d'une erreur : ce sont de vrais clients plus âgés. Dans lot_3, 18 % des clients ont plus de 60 ans, contre 0,2 % dans l'historique. La population ciblée a changé : c'est une **dérive**. La bonne réaction est donc de réentraîner le modèle, et peut-être d'élargir la règle du contrat, plutôt que de jeter les données.

**3. Pourquoi ne pas juger le nouveau modèle sur tout lot_3 ?**
Le nouveau modèle a appris sur la moitié `appris` de lot_3. Le juger sur tout lot_3 reviendrait à le noter en partie sur des clients qu'il a déjà vus : son coût serait trop bas, et la comparaison serait injuste envers l'ancien modèle. On juge donc les deux modèles sur l'autre moitié (`juge`), qu'aucun des deux n'a vue.

**4. L'étape ② (la dérive) avec nos mots.**
On compare la distribution de l'âge, du solde et du nombre d'appels entre l'historique, c'est-à-dire ce que le modèle en production a appris, et le dernier lot arrivé. Le PSI mesure l'écart entre les deux distributions, intervalle par intervalle (les déciles de l'historique). Il vaut 0 si les distributions sont identiques. Il y a dérive dès qu'une seule colonne dépasse 0,2. Seul lot_3 dérive : les trois colonnes y dépassent 0,28.

**5. L'étape ③ (le réentraînement) avec nos mots.**
On compare deux hgb. L'ancien a appris sur l'historique seul. Le nouveau a appris sur l'historique, lot_1, lot_2 et la moitié de lot_3. Les deux sont jugés sur les mêmes clients : l'autre moitié de lot_3, jamais vue, au même seuil métier de 0,10. Le nouveau devient @champion seulement s'il coûte moins cher que l'ancien. Sinon, il est seulement inscrit en @challenger, et la production ne change pas.

**6. Les mêmes hyperparamètres que le champion du TP 3 ? Faut-il refaire la recherche ?**
Non. `build_pipeline("hgb")` utilise les valeurs par défaut, `learning_rate = 0.1`, alors que le champion du TP 3 avait été réglé à `learning_rate = 0.05` par la recherche. Refaire la recherche à chaque réentraînement serait long, puisqu'il faut relancer toute la validation croisée, et le réentraînement automatique doit rester rapide et simple. En pratique, on garde des hyperparamètres fixes pour réentraîner, et on relance la recherche de temps en temps : quand le nouveau modèle ne bat plus l'ancien, ou quand la dérive est forte, comme ici. Le mieux serait de réutiliser les meilleurs paramètres trouvés au TP 3 plutôt que les valeurs par défaut.
