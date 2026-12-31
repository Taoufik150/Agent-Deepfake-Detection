from pathlib import Path
from io import BytesIO

import numpy as np
from PIL import Image, ImageChops, ImageEnhance, ImageOps


def analyze_ela(file_path: str, quality: int = 90) -> dict:
    """
    Analyse ELA (Error Level Analysis) d'une image JPEG.

    Compare l'image originale avec une version recompressée
    afin de visualiser les différences de compression.
    """

    path = Path(file_path)

    if not path.exists():
        return {
            "status": "ERROR",
            "error": "Image introuvable"
        }

    if not 1 <= quality <= 100:
        return {
            "status": "ERROR",
            "error": "La qualité JPEG doit être comprise entre 1 et 100"
        }

    try:
        # 1. Charger l'image
        with Image.open(path) as original:
            if original.format != "JPEG":
                return {
                    "status": "NOT_APPLICABLE",
                    "filename": path.name,
                    "reason": "ELA est appliquée ici uniquement aux images JPEG."
                }

            image = ImageOps.exif_transpose(original).convert("RGB")

        # 2. Recompresser l'image en mémoire
        buffer = BytesIO()

        image.save(
            buffer,
            format="JPEG",
            quality=quality
        )

        buffer.seek(0)

        with Image.open(buffer) as compressed:
            compressed_image = compressed.convert("RGB")

        # 3. Calculer la différence entre les deux images
        difference = ImageChops.difference(
            image,
            compressed_image
        )

        # 4. Amplifier les différences pour visualisation
        ela_image = ImageEnhance.Brightness(
            difference
        ).enhance(10)

        # 5. Extraire les statistiques
        ela_array = np.asarray(difference, dtype=np.float32)

        ela_mean = float(np.mean(ela_array))
        ela_std = float(np.std(ela_array))
        ela_max = int(np.max(ela_array))

        # Pourcentage de pixels ayant une différence
        pixel_differences = np.max(ela_array, axis=2)

        changed_ratio = float(
            np.mean(pixel_differences > 0) * 100
        )

        # 6. Sauvegarder la carte ELA
        output_dir = Path("preuves/ela")
        output_dir.mkdir(parents=True, exist_ok=True)

        output_path = output_dir / f"{path.stem}_ela.png"

        ela_image.save(output_path)

        # 7. Retourner les résultats
        return {
            "status": "SUCCESS",
            "filename": path.name,
            "format": "JPEG",
            "width": image.width,
            "height": image.height,
            "jpeg_quality": quality,
            "ela_mean": ela_mean,
            "ela_std": ela_std,
            "ela_max": ela_max,
            "changed_pixels_percent": changed_ratio,
            "evidence_path": str(output_path),
            "explanation": (
                "Carte ELA calculée par comparaison entre l'image "
                "originale et une version recompressée en JPEG. "
                "Les différences observées constituent des indices "
                "à interpréter avec les autres analyses, et non "
                "une preuve directe de manipulation."
            )
        }

    except Exception as error:
        return {
            "status": "ERROR",
            "error": str(error)
        }
