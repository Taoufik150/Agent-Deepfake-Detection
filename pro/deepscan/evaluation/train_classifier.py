"""Entraînement du classifieur d'images (ResNet-18 pré-entraîné sur ImageNet).

Usage (sur Colab avec GPU) :
    python -m deepscan.evaluation.train_classifier --data /content/drive/MyDrive/DeepScan --epochs 5

Lit le manifeste produit par deepscan.data.prepare_images, garde le meilleur
modèle selon l'AUC de validation et écrit les métriques de test dans
reports/results/classifier_metrics.json.
"""
import argparse
import json
import os
import time

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from deepscan.evaluation.dataset import charger_manifeste
from deepscan.tools.classifier import CROP, construire_modele

NORMALISATION = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])


class Images(Dataset):
    def __init__(self, df, transform):
        self.chemins, self.y, self.transform = df["chemin"].tolist(), df["y"].tolist(), transform

    def __len__(self):
        return len(self.chemins)

    def __getitem__(self, i):
        with Image.open(self.chemins[i]) as img:
            return self.transform(img.convert("RGB")), self.y[i]


def evaluer(modele, chargeur, appareil):
    modele.eval()
    probas, verites = [], []
    with torch.no_grad():
        for x, y in chargeur:
            probas += torch.softmax(modele(x.to(appareil)), dim=1)[:, 1].cpu().tolist()
            verites += y.tolist()
    probas, verites = np.array(probas), np.array(verites)
    predits = (probas >= 0.5).astype(int)
    return {
        "auc": float(roc_auc_score(verites, probas)),
        "accuracy": float(accuracy_score(verites, predits)),
        "f1": float(f1_score(verites, predits)),
        "confusion_matrix": confusion_matrix(verites, predits).tolist(),
        "n": int(len(verites)),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/processed")
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--out", default="models/image_classifier.pt")
    p.add_argument("--no-pretrained", action="store_true", help="sans poids ImageNet (tests hors ligne)")
    p.add_argument("--limit", type=int, default=0, help="nombre max d'images par split (tests rapides)")
    args = p.parse_args()

    torch.manual_seed(42)
    appareil = "cuda" if torch.cuda.is_available() else "cpu"
    print("Appareil :", appareil)

    entrainement = transforms.Compose([
        transforms.RandomCrop(CROP, pad_if_needed=True),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        NORMALISATION,
    ])
    evaluation = transforms.Compose([transforms.CenterCrop(CROP), transforms.ToTensor(), NORMALISATION])

    def split(nom, transform, melanger):
        df = charger_manifeste("image", args.data, nom)
        if args.limit:
            df = df.groupby("label").head(args.limit // 2)
        return DataLoader(Images(df, transform), batch_size=args.batch, shuffle=melanger, num_workers=2)

    train, val, test = split("train", entrainement, True), split("validation", evaluation, False), split("test", evaluation, False)
    print(f"train {len(train.dataset)}, validation {len(val.dataset)}, test {len(test.dataset)}")

    modele = construire_modele(pretrained=not args.no_pretrained).to(appareil)
    optimiseur = torch.optim.AdamW(modele.parameters(), lr=args.lr, weight_decay=1e-4)
    perte = torch.nn.CrossEntropyLoss()
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)

    meilleure_auc, historique = -1.0, []
    for epoque in range(1, args.epochs + 1):
        debut = time.time()
        modele.train()
        total = 0.0
        for x, y in train:
            x, y = x.to(appareil), y.to(appareil)
            optimiseur.zero_grad()
            l = perte(modele(x), y)
            l.backward()
            optimiseur.step()
            total += l.item() * len(y)
        resultat = evaluer(modele, val, appareil)
        historique.append({"epoch": epoque, "train_loss": total / len(train.dataset), **resultat})
        print(f"époque {epoque} | perte {total / len(train.dataset):.4f} | val AUC {resultat['auc']:.4f} "
              f"| val acc {resultat['accuracy']:.4f} | {time.time() - debut:.0f} s")
        if resultat["auc"] > meilleure_auc:
            meilleure_auc = resultat["auc"]
            torch.save(modele.state_dict(), args.out)

    modele.load_state_dict(torch.load(args.out, map_location=appareil, weights_only=True))
    resultat_test = evaluer(modele, test, appareil)
    print("Test :", json.dumps(resultat_test))

    os.makedirs("reports/results", exist_ok=True)
    with open("reports/results/classifier_metrics.json", "w", encoding="utf-8") as f:
        json.dump({"model": "resnet18", "crop": CROP, "epochs": args.epochs, "lr": args.lr,
                   "best_val_auc": meilleure_auc, "history": historique, "test": resultat_test}, f, indent=2)
    print("Modèle :", args.out, "| métriques : reports/results/classifier_metrics.json")


if __name__ == "__main__":
    main()
