from pathlib import Path

import cv2
import numpy as np


def analyze_noise(file_path: str) -> dict:
    """
    Analyse le bruit numérique d'une image.

    Compare l'image originale avec une version floutée
    pour extraire les résidus de haute fréquence.
    """

    path = Path(file_path)

    if not path.exists():
        return {
            "status": "ERROR",
            "error": "Image introuvable"
        }

    try:
        # 1. Charger l'image
        image = cv2.imread(str(path))

        if image is None:
            return {
                "status": "ERROR",
                "error": "Impossible de lire l'image"
            }

        # 2. Conversion en niveaux de gris
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        # 3. Appliquer un flou gaussien
        blurred = cv2.GaussianBlur(
            gray,
            (5, 5),
            0
        )

        # 4. Extraire le résidu
        residual = cv2.absdiff(gray, blurred)

        # 5. Calculer les statistiques
        noise_mean = float(np.mean(residual))
        noise_std = float(np.std(residual))
        noise_max = int(np.max(residual))

        # 6. Calculer l'énergie du bruit
        noise_energy = float(np.mean(residual.astype(np.float32) ** 2))

        # 7. Normaliser la carte de bruit pour la visualisation
        noise_map = cv2.normalize(
            residual,
            None,
            0,
            255,
            cv2.NORM_MINMAX
        )

        # 8. Créer le dossier des preuves
        output_dir = Path("preuves/noise")
        output_dir.mkdir(parents=True, exist_ok=True)

        # 9. Enregistrer la carte de bruit
        output_path = output_dir / f"{path.stem}_noise.png"

        cv2.imwrite(str(output_path), noise_map)

        return {
            "status": "SUCCESS",
            "filename": path.name,
            "width": int(gray.shape[1]),
            "height": int(gray.shape[0]),
            "noise_mean": noise_mean,
            "noise_std": noise_std,
            "noise_max": noise_max,
            "noise_energy": noise_energy,
            "evidence_path": str(output_path),
            "explanation": (
                "Carte de résidus calculée à partir de la différence "
                "entre l'image originale et son approximation floutée. "
                "Ces mesures décrivent les hautes fréquences locales "
                "et ne constituent pas une preuve de manipulation."
            )
        }

    except Exception as error:
        return {
            "status": "ERROR",
            "error": str(error)
        }
