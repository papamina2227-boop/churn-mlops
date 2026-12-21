# tests/conftest.py
# Pytest lit ce fichier tout seul et partage
# les fixtures avec tous les tests du dossier, sans import.

import pytest # outil de test, fournit @pytest.fixture

from src.make_dataset import make_dataset # fabrique des clients fictifs
from src.preprocessing import FEATURES, TARGET, build_model
    # FEATURES : les 4 colonnes d'entrée : age, gender, tenure, monthly_charges
    # TARGET : la colonne à prédire : churn
    # build_model : construit le Pipeline : imputation + one-hot + forêt

# Déclare une fixture : pytest l'exécute et donne son résultat aux tests.
# scope="session" : exécutée une seule fois pour toute la commande pytest.
@pytest.fixture(scope="session")
def small_model():
    """Petit modèle entraîné en 1 s : les tests ne dépendent ni de MLflow ni du réseau."""
    # Crée 300 clients fictifs en mémoire (pas besoin de data/raw.csv).
    # seed=0 fixe le hasard : mêmes données à chaque exécution.
    df = make_dataset(n=300, seed=0)
    # Sépare les entrées (X) et la réponse à apprendre (y).
    X = df[FEATURES]
    y = df[TARGET]
    # Même Pipeline que dans train.py, mais en petit pour aller vite :
    # 10 arbres, profondeur maximale de 3.
    model = build_model(n_estimators=10, max_depth=3)
    # Entraîne tout le Pipeline : preprocessing, puis forêt.
    model.fit(X, y)
    # Tout test qui a un paramètre nommé small_model reçoit ce modèle.
    return model