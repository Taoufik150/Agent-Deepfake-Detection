import os
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

# Poids du modèle entraîné par deepscan/evaluation/train_classifier.py
WEIGHTS_PATH = os.getenv("DEEPSCAN_CLASSIFIER_WEIGHTS", "models/image_classifier.pt")
CROP = 224

_modele = None


def construire_modele(pretrained: bool = False):
    """ResNet-18 avec une sortie à 2 classes (0 = real, 1 = fake)."""
    import torch.nn as nn
    from torchvision.models import ResNet18_Weights, resnet18

    modele = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
    modele.fc = nn.Linear(modele.fc.in_features, 2)
    return modele


def _charger_modele():
    global _modele
    if _modele is None:
        import torch

        modele = construire_modele(pretrained=False)
        etat = torch.load(WEIGHTS_PATH, map_location="cpu", weights_only=True)
        modele.load_state_dict(etat)
        modele.eval()
        _modele = modele
    return _modele


def _decoupes(image: Image.Image) -> list:
    """Cinq découpes 224x224 sans redimensionnement (centre + 4 coins).

    On évite de redimensionner : le redimensionnement efface les traces
    fines laissées par les générateurs.
    """
    w, h = image.size
    if min(w, h) < CROP:
        facteur = CROP / min(w, h)
        image = image.resize((round(w * facteur), round(h * facteur)), Image.BICUBIC)
        w, h = image.size
    positions = [((w - CROP) // 2, (h - CROP) // 2), (0, 0), (w - CROP, 0), (0, h - CROP), (w - CROP, h - CROP)]
    return [image.crop((x, y, x + CROP, y + CROP)) for x, y in positions]


def _tenseur(images: list):
    import torch

    moyenne = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    ecart = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    x = torch.from_numpy(np.stack([np.asarray(i, dtype=np.float32) / 255.0 for i in images])).permute(0, 3, 1, 2)
    return (x - moyenne) / ecart


def _grad_cam(modele, x):
    """Carte Grad-CAM de la classe « fake » sur la dernière couche convolutive."""
    import torch

    activations, gradients = {}, {}
    couche = modele.layer4
    h1 = couche.register_forward_hook(lambda m, i, o: activations.__setitem__("a", o))
    h2 = couche.register_full_backward_hook(lambda m, gi, go: gradients.__setitem__("g", go[0]))
    try:
        modele.zero_grad()
        sortie = modele(x)
        sortie[:, 1].sum().backward()
        poids = gradients["g"].mean(dim=(2, 3), keepdim=True)
        carte = torch.relu((poids * activations["a"]).sum(dim=1))[0]
        carte = carte / (carte.max() + 1e-8)
        return carte.detach().numpy()
    finally:
        h1.remove()
        h2.remove()


def analyze_classifier(file_path: str, save_evidence: bool = True) -> dict:
    """
    Classifieur d'apprentissage profond (ResNet-18 affiné sur DeepScan).

    Renvoie la probabilité que l'image soit générée ou manipulée, moyenne
    sur cinq découpes, et une carte Grad-CAM des zones qui ont le plus
    pesé dans la décision.
    """

    path = Path(file_path)

    if not path.exists():
        return {
            "status": "ERROR",
            "error": "Image introuvable"
        }

    if not Path(WEIGHTS_PATH).exists():
        return {
            "status": "NOT_AVAILABLE",
            "filename": path.name,
            "reason": f"Modèle non trouvé ({WEIGHTS_PATH}). Lancer deepscan/evaluation/train_classifier.py."
        }

    try:
        import torch

        # 1. Charger l'image et le modèle
        with Image.open(path) as original:
            image = ImageOps.exif_transpose(original).convert("RGB")
        modele = _charger_modele()

        # 2. Prédiction sur cinq découpes
        decoupes = _decoupes(image)
        with torch.no_grad():
            probas = torch.softmax(modele(_tenseur(decoupes)), dim=1)[:, 1].numpy()
        proba_fake = float(probas.mean())

        # 3. Preuve visuelle : Grad-CAM sur la découpe centrale
        evidence_path = None
        if save_evidence:
            carte = _grad_cam(modele, _tenseur(decoupes[:1]).requires_grad_(True))
            centre = cv2.cvtColor(np.asarray(decoupes[0]), cv2.COLOR_RGB2BGR)
            chaleur = cv2.applyColorMap((cv2.resize(carte, (CROP, CROP)) * 255).astype(np.uint8), cv2.COLORMAP_JET)
            superpose = cv2.addWeighted(centre, 0.6, chaleur, 0.4, 0)

            output_dir = Path("preuves/classifier")
            output_dir.mkdir(parents=True, exist_ok=True)
            evidence_path = output_dir / f"{path.stem}_gradcam.png"
            cv2.imwrite(str(evidence_path), np.hstack([centre, superpose]))
            evidence_path = str(evidence_path)

        return {
            "status": "SUCCESS",
            "filename": path.name,
            "width": int(image.width),
            "height": int(image.height),
            "model": "resnet18",
            "fake_probability": proba_fake,
            "predicted_label": "fake" if proba_fake >= 0.5 else "real",
            "confidence": float(max(proba_fake, 1 - proba_fake)),
            "crop_probabilities": [float(p) for p in probas],
            "crop_disagreement": float(probas.std()),
            "evidence_path": evidence_path,
            "explanation": (
                "Probabilité calculée par un ResNet-18 affiné sur des images "
                "réelles et générées (Midjourney, DALL-E, Stable Diffusion), "
                "moyennée sur cinq découpes 224x224. La carte Grad-CAM montre "
                "les zones qui ont le plus pesé. Le modèle peut se tromper sur "
                "des générateurs ou des traitements absents de l'entraînement."
            )
        }

    except Exception as error:
        return {
            "status": "ERROR",
            "error": str(error)
        }
