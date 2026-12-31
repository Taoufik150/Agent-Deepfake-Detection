"""Audio : Fake-or-Real (FoR), version for-2sec (York University).

- tirage équilibré par split : 1000 / 250 / 250 fichiers par classe ;
- même format pour tous : 16 kHz, mono, exactement 2 s, WAV 16 bits.

Usage : python -m deepscan.data.prepare_audio --out data/processed
"""
import argparse
import glob
import os
import random
import tarfile
import urllib.request

import librosa
import pandas as pd
import soundfile as sf

from deepscan.data.common import dossier_sortie, ecrire_manifeste, fixer_graine

URL = "https://bil.eecs.yorku.ca/share/for-2sec.tar.gz"
NOMBRE = {"train": 1000, "validation": 250, "test": 250}
SR, DUREE = 16000, 2.0


def telecharger(cache: str) -> list:
    os.makedirs(cache, exist_ok=True)
    if not glob.glob(f"{cache}/**/*.wav", recursive=True):
        archive = os.path.join(cache, "for-2sec.tar.gz")
        if not os.path.exists(archive):
            print("Téléchargement de", URL)
            urllib.request.urlretrieve(URL, archive)
        with tarfile.open(archive) as t:
            t.extractall(cache)
    return glob.glob(f"{cache}/**/*.wav", recursive=True)


def split_de(chemin: str) -> str:
    c = chemin.lower()
    return "train" if "train" in c else "validation" if "valid" in c else "test"


def label_de(chemin: str):
    parties = chemin.lower().split(os.sep)
    return "fake" if "fake" in parties else "real" if "real" in parties else None


def decrire(chemin: str) -> dict:
    i = sf.info(chemin)
    return {"sr": i.samplerate, "canaux": i.channels, "duree": round(i.duration, 2), "format": i.subtype}


def auditer(fichiers: list, n: int = 300) -> None:
    lignes = []
    for lab in ("real", "fake"):
        groupe = [f for f in fichiers if label_de(f) == lab]
        lignes += [{"label": lab, **decrire(f)} for f in random.sample(groupe, min(n, len(groupe)))]
    audit = pd.DataFrame(lignes)
    print("Avant harmonisation (échantillon) :")
    print(audit.groupby("label").agg(sr=("sr", lambda s: s.value_counts().to_dict()),
                                     canaux=("canaux", lambda s: s.value_counts().to_dict()),
                                     duree_med=("duree", "median")))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="data/processed")
    p.add_argument("--cache", default="data/raw/for-2sec")
    args = p.parse_args()

    fixer_graine()
    fichiers = telecharger(args.cache)
    print(len(fichiers), "fichiers audio")
    auditer(fichiers)

    sortie = dossier_sortie(args.out, "audio")
    manifeste = []
    for split, n in NOMBRE.items():
        for lab in ("real", "fake"):
            groupe = [f for f in fichiers if split_de(f) == split and label_de(f) == lab]
            for k, f in enumerate(random.sample(groupe, min(n, len(groupe)))):
                y, _ = librosa.load(f, sr=SR, mono=True)
                y = librosa.util.fix_length(y, size=int(SR * DUREE))
                dossier = os.path.join(sortie, split, lab)
                os.makedirs(dossier, exist_ok=True)
                chemin = os.path.join(dossier, f"{split}_{lab}_{k:05d}.wav")
                sf.write(chemin, y, SR, subtype="PCM_16")
                manifeste.append({"chemin": os.path.relpath(chemin, args.out), "split": split,
                                  "label": lab, "origine": os.path.basename(f)})
    ecrire_manifeste(manifeste, args.out, "manifeste_audio.csv")


if __name__ == "__main__":
    main()
