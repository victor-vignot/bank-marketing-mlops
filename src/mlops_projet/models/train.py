"""Entraîne un modèle, choisit son seuil et enregistre tout dans MLflow.

Usage : uv run python -m mlops_projet.models.train --model hgb
"""

import argparse
import hashlib  # pour l'empreinte md5 du fichier de données
import subprocess  # pour lancer « git status » depuis Python

import mlflow
import numpy as np
from sklearn.metrics import average_precision_score

from mlops_projet.data.load import DATA_PATH
from mlops_projet.data.split import SEED, charger_et_decouper
from mlops_projet.models.evaluate import cout_metier, meilleur_seuil
from mlops_projet.models.pipeline import MODELES, SCALERS
from mlops_projet.models.tuning import rechercher

SEUILS = np.round(np.arange(0.05, 0.55, 0.05), 2)  # 0.05, 0.10, …, 0.50
TRUSTED_TYPES = [  # types que MLflow doit accepter pour enregistrer nos modèles
    "sklearn.ensemble._hist_gradient_boosting.predictor.TreePredictor",
    "sklearn.model_selection._split.StratifiedKFold",
    "sklearn.tree._tree.Tree",
]


def main() -> None:
    parser = argparse.ArgumentParser()  # lit --model et --scaler dans le terminal
    parser.add_argument("--model", default="logreg", choices=MODELES)
    parser.add_argument("--scaler", default="standard", choices=list(SCALERS))
    args = parser.parse_args()

    X_train, X_val, X_test, y_train, y_val, y_test = charger_et_decouper()
    with open(DATA_PATH, "rb") as f:
        md5 = hashlib.md5(f.read()).hexdigest()  # empreinte des données
    dirty = (
        subprocess.run(  # dépôt modifié ?
            ["git", "status", "--porcelain"], capture_output=True, text=True
        ).stdout
        != ""
    )

    mlflow.set_tracking_uri("sqlite:///mlflow.db")  # où MLflow range les runs
    mlflow.set_experiment("bank-marketing")  # le dossier des runs du projet
    with mlflow.start_run(run_name=f"{args.model}-{args.scaler}"):  # 1 run
        recherche = rechercher(args.model, args.scaler, X_train, y_train)  # partie 1
        pipeline = recherche.best_estimator_  # le meilleur réglage, sur tout le train
        proba_val = pipeline.predict_proba(X_val)[:, 1]
        seuil, cout_val = meilleur_seuil(y_val, proba_val, SEUILS)  # choisi en validation
        proba_test = pipeline.predict_proba(X_test)[:, 1]

        mlflow.log_params(  # COMMENT : paramètres
            {
                "model": args.model,
                "scaler": args.scaler,
                "seuil": seuil,
                "seed": SEED,
                **recherche.best_params_,
            }
        )
        mlflow.log_metrics(  # CE QU'IL VAUT : métriques
            {
                "cv_pr_auc": recherche.best_score_,
                "pr_auc": average_precision_score(y_test, proba_test),
                "cout_val": cout_val,  # pour CHOISIR le modèle
                "cout_test": cout_metier(y_test, proba_test, seuil),  # pour ANNONCER
            }
        )
        mlflow.set_tags({"data_md5": md5, "git_dirty": dirty})  # quelles données, quel code
        mlflow.sklearn.log_model(  # le modèle lui-même
            pipeline, name="model", skops_trusted_types=TRUSTED_TYPES
        )
        print(f"{args.model}-{args.scaler} : seuil={seuil}, cout_val={cout_val:.0f} €")


if __name__ == "__main__":
    main()
