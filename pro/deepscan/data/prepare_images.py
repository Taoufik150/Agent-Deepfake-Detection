"""Images : midjourney-dalle-sd-dataset (Hugging Face).

- 20 % du train passe en validation, à égalité entre classes ;
- recadrage central TAILLE x TAILLE, sans redimensionnement ;
- même compression pour les deux classes (JPEG qualité 95), aucune métadonnée recopiée,
  pour que le format ou l'historique de compression ne trahisse pas la classe.

Usage : python -m deepscan.data.prepare_images --out data/processed
"""
import argparse
import glob
import io
import json
import os
import random

import pandas as pd
import pyarrow.parquet as pq
from huggingface_hub import snapshot_download
from PIL import Image, ImageOps

from deepscan.data.common import dossier_sortie, ecrire_manifeste, fixer_graine

DEPOT = "julienlucas/midjourney-dalle-sd-dataset"


def nom_label(valeur) -> str:
    v = str(valeur).lower()
    if "fake" in v:
        return "fake"
    if "real" in v:
        return "real"
    raise ValueError(f"Label inconnu : {valeur}")


def noms_classes(fichier: str, colonne: str) -> list:
    """Noms des classes déclarés dans le parquet (ex. ["fake", "real"])."""
    meta = pq.read_schema(fichier).metadata or {}
    infos = json.loads(meta.get(b"huggingface", b"{}"))
    return infos.get("info", {}).get("features", {}).get(colonne, {}).get("names", [])


def charger() -> list:
    racine = snapshot_download(DEPOT, repo_type="dataset", allow_patterns=["*.parquet"])
    fichiers = sorted(glob.glob(os.path.join(racine, "**", "*.parquet"), recursive=True))
    print(len(fichiers), "fichiers parquet")
    lignes = []
    for f in fichiers:
        split = "test" if "test" in os.path.basename(f).lower() else "train"
        df = pd.read_parquet(f)
        col_img = "image" if "image" in df.columns else df.columns[0]
        col_lab = next(c for c in df.columns if c.lower() in ("label", "labels", "class", "classe"))
        noms = noms_classes(f, col_lab)
        for img, lab in zip(df[col_img], df[col_lab]):
            if not isinstance(lab, str):
                if not noms:
                    raise ValueError(f"Label numérique sans nom de classe dans {f}")
                lab = noms[int(lab)]
            octets = img.get("bytes") if isinstance(img, dict) else img
            lignes.append({"split": split, "label": nom_label(lab), "octets": octets})
    return lignes


def separer_validation(lignes: list, part: float = 0.2) -> None:
    for lab in ("real", "fake"):
        groupe = [l for l in lignes if l["split"] == "train" and l["label"] == lab]
        for l in random.sample(groupe, int(len(groupe) * part)):
            l["split"] = "validation"


def harmoniser(lignes: list, sortie: str, taille: int, qualite: int) -> tuple:
    manifeste, ecartees, illisibles = [], 0, 0
    for i, l in enumerate(lignes):
        try:
            img = Image.open(io.BytesIO(l["octets"]))
            try:
                img = ImageOps.exif_transpose(img)
            except Exception:
                pass
            img = img.convert("RGB")
        except Exception:
            illisibles += 1
            continue
        if min(img.size) < taille:
            ecartees += 1
            continue
        g, h = (img.width - taille) // 2, (img.height - taille) // 2
        img = img.crop((g, h, g + taille, h + taille))
        dossier = os.path.join(sortie, l["split"], l["label"])
        os.makedirs(dossier, exist_ok=True)
        chemin = os.path.join(dossier, f"{l['split']}_{l['label']}_{i:05d}.jpg")
        img.save(chemin, "JPEG", quality=qualite)
        manifeste.append({"chemin": os.path.relpath(chemin, os.path.dirname(sortie)),
                          "split": l["split"], "label": l["label"]})
    return manifeste, ecartees, illisibles


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="data/processed")
    p.add_argument("--taille", type=int, default=512)
    p.add_argument("--qualite", type=int, default=95)
    args = p.parse_args()

    fixer_graine()
    lignes = charger()
    separer_validation(lignes)
    sortie = dossier_sortie(args.out, "images")
    manifeste, ecartees, illisibles = harmoniser(lignes, sortie, args.taille, args.qualite)
    print(f"{ecartees} écartées (< {args.taille} px), {illisibles} illisibles")
    ecrire_manifeste(manifeste, args.out, "manifeste_images.csv")


if __name__ == "__main__":
    main()
