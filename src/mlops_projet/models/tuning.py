"""Recherche des hyperparamètres d'un modèle, sur le train seulement.

Usage : uv run python -m mlops_projet.models.tuning --model logreg --scaler standard
"""

import argparse

import pandas as pd
from sklearn.model_selection import GridSearchCV, StratifiedKFold

from mlops_projet.data.split import charger_et_decouper
from mlops_projet.models.pipeline import MODELES, SCALERS, build_pipeline

# valeurs à essayer ; modele__C = « le paramètre C de l'étape modele du pipeline »
GRILLES = {
    "logreg": {"modele__C": [0.01, 0.1, 1.0]},
    "hgb": {"modele__learning_rate": [0.05, 0.1], "modele__max_depth": [3, None]},
    "rf": {"modele__max_depth": [10, None], "modele__min_samples_leaf": [1, 5]},
    "knn": {"modele__n_neighbors": [25, 50, 100]},
}


def rechercher(model: str, scaler: str, X: pd.DataFrame, y: pd.Series) -> GridSearchCV:
    """Essaie toute la grille du modèle en validation croisée et renvoie la recherche."""
    recherche = GridSearchCV(
        build_pipeline(model, scaler),
        GRILLES[model],
        scoring="average_precision",  # la PR AUC
        cv=StratifiedKFold(3, shuffle=True, random_state=42),
        n_jobs=-1,
    )
    return recherche.fit(X, y)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="logreg", choices=MODELES)
    parser.add_argument("--scaler", default="standard", choices=list(SCALERS))
    args = parser.parse_args()

    X_train, _, _, y_train, _, _ = charger_et_decouper()  # on ne cherche QUE sur le train
    recherche = rechercher(args.model, args.scaler, X_train, y_train)

    resultats = recherche.cv_results_
    for params, score in zip(resultats["params"], resultats["mean_test_score"], strict=True):
        print(f"{params} -> PR AUC (CV) = {score:.3f}")
    print(f"Meilleur {args.model}-{args.scaler} : {recherche.best_params_}")
    print(f"PR AUC (CV) = {recherche.best_score_:.3f}")


if __name__ == "__main__":
    main()
