from pathlib import Path

import cv2
import numpy as np


def analyze_frequency(file_path: str) -> dict:
    """
    Analyse fréquentielle d'une image avec la FFT 2D.

    Calcule le spectre fréquentiel et extrait des statistiques
    sur les basses et hautes fréquences.
    """

    path = Path(file_path)

    if not path.exists():
        return {
            "status": "ERROR",
            "error": "Image introuvable"
        }

    try:
        # 1. Charger l'image en niveaux de gris
        image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)

        if image is None:
            return {
                "status": "ERROR",
                "error": "Impossible de lire l'image"
            }

        height, width = image.shape

        # 2. Calculer la transformée de Fourier 2D
        fft = np.fft.fft2(image)

        # 3. Centrer les basses fréquences
        fft_shift = np.fft.fftshift(fft)

        # 4. Calculer le spectre de magnitude
        magnitude = np.abs(fft_shift)

        # Échelle logarithmique pour visualiser le spectre
        spectrum = np.log1p(magnitude)

        # 5. Construire les masques fréquentiels
        center_y = height // 2
        center_x = width // 2

        y, x = np.ogrid[:height, :width]

        distance = np.sqrt(
            (x - center_x) ** 2 +
            (y - center_y) ** 2
        )

        max_radius = min(height, width) / 2

        # Rayon central : 10 % du rayon maximal
        low_mask = distance <= (0.10 * max_radius)
        high_mask = ~low_mask

        # 6. Calculer l'énergie fréquentielle
        power_spectrum = magnitude ** 2

        total_energy = float(np.sum(power_spectrum))
        low_energy = float(np.sum(power_spectrum[low_mask]))
        high_energy = float(np.sum(power_spectrum[high_mask]))

        if total_energy > 0:
            low_ratio = low_energy / total_energy
            high_ratio = high_energy / total_energy
        else:
            low_ratio = 0.0
            high_ratio = 0.0

        # 7. Statistiques du spectre
        spectrum_mean = float(np.mean(spectrum))
        spectrum_std = float(np.std(spectrum))
        spectrum_max = float(np.max(spectrum))

        # 8. Normaliser le spectre pour visualisation
        spectrum_image = cv2.normalize(
            spectrum,
            None,
            0,
            255,
            cv2.NORM_MINMAX
        ).astype(np.uint8)

        # 9. Sauvegarder la preuve visuelle
        output_dir = Path("preuves/frequency")
        output_dir.mkdir(parents=True, exist_ok=True)

        output_path = output_dir / f"{path.stem}_spectrum.png"

        cv2.imwrite(str(output_path), spectrum_image)

        # 10. Retourner les résultats
        return {
            "status": "SUCCESS",
            "filename": path.name,
            "width": int(width),
            "height": int(height),
            "spectrum_mean": spectrum_mean,
            "spectrum_std": spectrum_std,
            "spectrum_max": spectrum_max,
            "total_frequency_energy": total_energy,
            "low_frequency_ratio": float(low_ratio),
            "high_frequency_ratio": float(high_ratio),
            "evidence_path": str(output_path),
            "explanation": (
                "Analyse fréquentielle réalisée avec la FFT 2D. "
                "Les ratios décrivent la répartition de l'énergie "
                "fréquentielle selon un masque radial. "
                "Ils ne constituent pas, seuls, une preuve de manipulation."
            )
        }

    except Exception as error:
        return {
            "status": "ERROR",
            "error": str(error)
        }
