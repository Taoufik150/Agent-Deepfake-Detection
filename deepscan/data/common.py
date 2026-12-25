"""Outils communs aux scripts de préparation des données."""
import os
import random

import pandas as pd

SPLITS = ("train", "validation", "test")
CLASSES = ("real", "fake")


def dossier_sortie(base: str, media: str) -> str:
    """Dossier racine d'un média, par exemple data/processed/images."""
    chemin = os.path.join(base, media)
    os.makedirs(chemin, exist_ok=True)
    return chemin


def fixer_graine(graine: int = 42) -> None:
    random.seed(graine)


def ecrire_manifeste(lignes: list, base: str, nom: str) -> pd.DataFrame:
    """Écrit le manifeste CSV et affiche la répartition split × classe."""
    manifeste = pd.DataFrame(lignes)
    manifeste.to_csv(os.path.join(base, nom), index=False)
    print(f"\n{len(manifeste)} fichiers -> {os.path.join(base, nom)}")
    if len(manifeste):
        print(pd.crosstab(manifeste["split"], manifeste["label"], margins=True))
    return manifeste


def identifiants_kaggle() -> None:
    """Récupère KAGGLE_USERNAME / KAGGLE_KEY depuis les secrets Colab si besoin (jamais dans le code)."""
    if os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY"):
        return
    try:
        from google.colab import userdata
        os.environ["KAGGLE_USERNAME"] = userdata.get("KAGGLE_USERNAME")
        os.environ["KAGGLE_KEY"] = userdata.get("KAGGLE_KEY")
    except Exception as erreur:
        raise RuntimeError("Définir KAGGLE_USERNAME et KAGGLE_KEY (variables d'environnement ou secrets Colab)") from erreur
