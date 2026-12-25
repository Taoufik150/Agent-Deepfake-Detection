"""Vidéo : nanduncs/1000-videos-split (Kaggle) — visages extraits de FaceForensics++ et Celeb-DF.

Le dataset contient des images PNG 128x128 nommées numéroVidéo_numéroImage.png.
- les images sont regroupées par vidéo ; une vidéo présente dans deux splits est retirée (fuite) ;
- même nombre de vidéos vraies et fausses par split ;
- un clip MP4 par vidéo est reconstruit (FPS images/s, TAILLE x TAILLE), mêmes réglages pour les deux classes.

Usage : python -m deepscan.data.prepare_video --out data/processed
Identifiants Kaggle : variables KAGGLE_USERNAME / KAGGLE_KEY ou secrets Colab.
"""
import argparse
import glob
import os
import subprocess
import zipfile

import cv2
import pandas as pd

from deepscan.data.common import dossier_sortie, ecrire_manifeste, fixer_graine, identifiants_kaggle

DATASET = "nanduncs/1000-videos-split"


def telecharger(cache: str) -> None:
    if glob.glob(f"{cache}/**/*.png", recursive=True):
        return
    identifiants_kaggle()
    os.makedirs(cache, exist_ok=True)
    subprocess.run(["kaggle", "datasets", "download", "-d", DATASET, "-p", cache], check=True)
    for z in glob.glob(f"{cache}/**/*.zip", recursive=True):
        with zipfile.ZipFile(z) as f:
            f.extractall(cache)
        os.remove(z)


def infos(f: str, cache: str) -> dict:
    parties = os.path.relpath(f, cache).lower().split(os.sep)
    split = next((("validation" if p.startswith("val") else p) for p in parties
                  if p in ("train", "test", "val", "valid", "validation")), None)
    label = next((p for p in reversed(parties[:-1]) if p in ("real", "fake")), None)
    nom = os.path.splitext(parties[-1])[0]
    video, _, image = nom.rpartition("_")
    return {"fichier": f, "split": split, "label": label, "video": video or nom,
            "image": int(image) if image.isdigit() else 0}


def ecrire_clip(images: list, chemin: str, fps: int, taille: int) -> None:
    sortie = cv2.VideoWriter(chemin, cv2.VideoWriter_fourcc(*"mp4v"), fps, (taille, taille))
    for f in images:
        img = cv2.imread(f)
        h, w = img.shape[:2]
        c = min(h, w)
        img = img[(h - c) // 2:(h - c) // 2 + c, (w - c) // 2:(w - c) // 2 + c]
        sortie.write(cv2.resize(img, (taille, taille), interpolation=cv2.INTER_AREA))
    sortie.release()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="data/processed")
    p.add_argument("--cache", default="data/raw/videos_src")
    p.add_argument("--fps", type=int, default=5)
    p.add_argument("--taille", type=int, default=256)
    args = p.parse_args()

    fixer_graine()
    telecharger(args.cache)
    df = pd.DataFrame([infos(f, args.cache) for f in glob.glob(f"{args.cache}/**/*.png", recursive=True)])
    df = df.dropna(subset=["split", "label"])
    df["cle"] = df["label"] + "/" + df["video"]
    print(len(df), "images,", df["cle"].nunique(), "vidéos")

    nb_splits = df.groupby("cle")["split"].nunique()
    print("Vidéos présentes dans plusieurs splits (retirées) :", int((nb_splits > 1).sum()))
    df = df[df["cle"].isin(nb_splits[nb_splits == 1].index)]

    videos = df.groupby(["cle", "split", "label"]).size().reset_index(name="nb_images")
    choisies = []
    for _, g in videos.groupby("split"):
        n = g["label"].value_counts().min()
        for lab in ("real", "fake"):
            choisies += g[g["label"] == lab].sample(n=n, random_state=42)["cle"].tolist()

    sortie = dossier_sortie(args.out, "video")
    manifeste = []
    for cle in choisies:
        g = df[df["cle"] == cle].sort_values("image")
        s, lab, vid = g["split"].iloc[0], g["label"].iloc[0], g["video"].iloc[0]
        dossier = os.path.join(sortie, s, lab)
        os.makedirs(dossier, exist_ok=True)
        chemin = os.path.join(dossier, f"{s}_{lab}_{vid}.mp4")
        ecrire_clip(g["fichier"].tolist(), chemin, args.fps, args.taille)
        manifeste.append({"chemin": os.path.relpath(chemin, args.out), "split": s, "label": lab,
                          "video": vid, "nb_images": len(g), "duree_s": round(len(g) / args.fps, 1)})
    ecrire_manifeste(manifeste, args.out, "manifeste_video.csv")

    gardees = df[df["cle"].isin(choisies)].copy()
    gardees["chemin"] = gardees["fichier"].map(lambda f: os.path.relpath(f, args.cache))
    gardees.drop(columns="fichier").to_csv(os.path.join(args.out, "manifeste_video_images.csv"), index=False)


if __name__ == "__main__":
    main()
