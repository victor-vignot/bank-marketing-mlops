# Qualité du code — séance 3

## Ruff
`ruff check` n'a trouvé aucune erreur avec les règles E, F, I, B et UP. `ruff format` a seulement remis en forme deux fichiers : les longues listes de `schema.py` et un test. Aucun `# noqa` n'a été ajouté.

## Ce que vérifient les 6 tests de `test_pipeline.py`

| Test | Ce qu'il vérifie | Ce qui casserait sans lui |
|---|---|---|
| `test_toutes_les_colonnes` | Chaque colonne de `build_features` est dans un seul groupe (numérique, catégorielle ou mois). | Une colonne oubliée serait jetée sans bruit par le ColumnTransformer. Une colonne en double serait encodée deux fois. |
| `test_proba_entre_0_et_1` | Les 4 modèles s'entraînent et renvoient des probabilités valides. | Un modèle mal construit ne serait découvert qu'au tuning ou en production. |
| `test_normalisation_choisie` | Le nom `robust` donne bien un RobustScaler (idem pour les 3). | Le dictionnaire SCALERS pourrait pointer vers le mauvais scaler, et toute la comparaison serait fausse. |
| `test_deterministe` | Deux entraînements identiques donnent les mêmes probabilités. | Sans graine fixe, les résultats ne seraient pas reproductibles, et deux runs MLflow ne seraient plus comparables. |
| `test_categorie_inconnue` | Un métier jamais vu (`astronaut`) ne fait pas planter la prédiction. | Sans `handle_unknown="ignore"`, la production planterait sur la première valeur nouvelle. |
| `test_noms_inconnus` | Un nom de modèle ou de normalisation inconnu lève une ValueError. | Une faute de frappe donnerait une erreur obscure, ou utiliserait un autre modèle sans prévenir. |

## Casser exprès

| Modification | Test qui échoue |
|---|---|
| `"month"` ajouté à CATEGORIELLES | `test_toutes_les_colonnes` (month est alors dans deux groupes) |
| `modele__n_neighbors` renommé en `modele__k` | `test_noms_de_grille_acceptes[knn]` (set_params refuse le nom) |
| `>=` remplacé par `>` dans `cout_metier` | Aucun avec les 4 cas du sujet, puis `test_cout_metier[0.4-60.0]` une fois le cas ajouté |

**Pourquoi `>` passait d'abord.** Aucun seuil testé (0,5 ; 0,3 ; 0,1 ; 0,0) n'est égal à une des probas (0,9 ; 0,4 ; 0,2 ; 0,05). Or `>` et `>=` ne diffèrent que pour une proba exactement égale au seuil. On a donc ajouté le cas seuil = 0,4. Avec `>=`, on appelle les clients 1 et 2 et on manque le 3e, soit 2 × 5 + 50 = 60 €. Avec `>`, on n'appelle que le 1er, soit 5 + 50 = 55 €.
