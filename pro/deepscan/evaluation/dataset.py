"""Lecture des manifestes produits par deepscan.data (un CSV par média)."""
import os

import pandas as pd

MANIFESTES = {"image": "manifeste_images.csv", "audio": "manifeste_audio.csv", "video": "manifeste_video.csv"}


def charger_manifeste(media: str, base: str = "data/processed", split: str | None = None) -> pd.DataFrame:
    """Renvoie chemin absolu, split et label (1 = fake, 0 = real) pour un média."""
    df = pd.read_csv(os.path.join(base, MANIFESTES[media]))
    df["chemin"] = df["chemin"].map(lambda c: c if os.path.isabs(c) else os.path.join(base, c))
    df["y"] = (df["label"] == "fake").astype(int)
    return df[df["split"] == split] if split else df
