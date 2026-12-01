import pytest

from mlops_projet.models.pipeline import MODELES, build_pipeline
from mlops_projet.models.tuning import GRILLES, rechercher


@pytest.mark.parametrize("model", MODELES)
def test_noms_de_grille_acceptes(model):
    # set_params plante si un nom de la grille n'existe pas dans le pipeline
    build_pipeline(model).set_params(**{nom: valeurs[0] for nom, valeurs in GRILLES[model].items()})


def test_rechercher_renvoie_une_valeur_de_la_grille(jeu):
    X, y = jeu
    recherche = rechercher("logreg", "standard", X, y)
    assert recherche.best_params_["modele__C"] in GRILLES["logreg"]["modele__C"]
