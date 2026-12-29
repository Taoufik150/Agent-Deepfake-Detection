"""Pouvoir de séparation des mesures d'image sur le jeu DeepScan (real vs fake).

Usage :
    python -m deepscan.evaluation.evaluate --data /content/drive/MyDrive/DeepScan --n 300

Pour chaque mesure numérique des outils, calcule l'AUC (orientée dans le
meilleur sens), la p-value de Mann-Whitney et le d de Cohen, sur un
échantillon équilibré du split de test. Même méthode que evaluate_features.py.
"""
import argparse
import os
import tempfile

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu
from sklearn.metrics import roc_auc_score

from deepscan.evaluation.dataset import charger_manifeste
from deepscan.tools.bitplanes import analyze_bitplanes
from deepscan.tools.statistical import analyze_statistics

OUTILS = {
    "statistical": lambda f: analyze_statistics(f, save_evidence=False),
    "bitplanes": lambda f: analyze_bitplanes(f, save_evidence=False),
}


def aplatir(d, prefixe=""):
    sortie = {}
    for k, v in d.items():
        nom = f"{prefixe}.{k}" if prefixe else k
        if isinstance(v, dict):
            sortie.update(aplatir(v, nom))
        elif isinstance(v, (int, float)) and not isinstance(v, bool):
            sortie[nom] = float(v)
    return sortie


def separation(df: pd.DataFrame) -> pd.DataFrame:
    lignes = []
    for mesure in [c for c in df.columns if c not in ("label", "y", "chemin")]:
        sous = df[["y", mesure]].dropna()
        real, fake = sous[sous["y"] == 0][mesure], sous[sous["y"] == 1][mesure]
        if len(real) < 2 or len(fake) < 2 or sous[mesure].nunique() < 2:
            continue
        auc = roc_auc_score(sous["y"], sous[mesure])
        ecart = np.sqrt(((len(real) - 1) * real.var() + (len(fake) - 1) * fake.var()) / (len(real) + len(fake) - 2))
        lignes.append({
            "metric": mesure,
            "AUC": round(max(auc, 1 - auc), 4),
            "direction": "fake > real" if auc >= 0.5 else "fake < real",
            "p_value": mannwhitneyu(real, fake).pvalue,
            "Cohens_d": round((fake.mean() - real.mean()) / ecart, 4) if ecart > 0 else 0.0,
            "real_median": round(real.median(), 5),
            "fake_median": round(fake.median(), 5),
        })
    return pd.DataFrame(lignes).sort_values("AUC", ascending=False)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/processed")
    p.add_argument("--split", default="test")
    p.add_argument("--n", type=int, default=300, help="images par classe")
    p.add_argument("--out", default="reports/results/deepscan_image_feature_evaluation.csv")
    args = p.parse_args()

    df = charger_manifeste("image", args.data, args.split)
    df = df.groupby("label", group_keys=False).apply(lambda g: g.sample(min(args.n, len(g)), random_state=42))
    print(f"{len(df)} images ({args.split})")

    lignes = []
    with tempfile.TemporaryDirectory():
        for i, (chemin, y) in enumerate(zip(df["chemin"], df["y"])):
            mesures = {"chemin": chemin, "y": y}
            for nom, outil in OUTILS.items():
                r = outil(chemin)
                if r.get("status") == "SUCCESS":
                    mesures.update(aplatir(r, f"{nom}_result"))
            lignes.append(mesures)
            if (i + 1) % 100 == 0:
                print(f"{i + 1}/{len(df)}")

    resultats = separation(pd.DataFrame(lignes))
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    resultats.to_csv(args.out, index=False)
    print(resultats.head(20).to_string(index=False))
    print("\nRésultats :", args.out)


if __name__ == "__main__":
    main()
