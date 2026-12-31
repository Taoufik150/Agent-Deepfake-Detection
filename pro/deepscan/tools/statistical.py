from pathlib import Path

import cv2
import numpy as np
from scipy.stats import kurtosis, skew

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def _entropie(histogramme: np.ndarray) -> float:
    p = histogramme / max(histogramme.sum(), 1)
    p = p[p > 0]
    return float(abs(-(p * np.log2(p)).sum()))


def _correlation(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a.astype(np.float64).ravel(), b.astype(np.float64).ravel()
    if a.std() == 0 or b.std() == 0:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def analyze_statistics(file_path: str, save_evidence: bool = True) -> dict:
    """
    Analyse statistique globale d'une image.

    Mesure la distribution des pixels (moments, entropie, régularité de
    l'histogramme), la corrélation entre pixels voisins et entre canaux,
    et l'homogénéité de la variance locale par blocs 8x8.
    """

    path = Path(file_path)

    if not path.exists():
        return {
            "status": "ERROR",
            "error": "Image introuvable"
        }

    try:
        # 1. Charger l'image
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)

        if image is None:
            return {
                "status": "ERROR",
                "error": "Impossible de lire l'image"
            }

        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        height, width = gray.shape

        # 2. Moments de chaque canal
        canaux = {}
        for i, nom in enumerate(("red", "green", "blue")):
            c = rgb[:, :, i].astype(np.float64).ravel()
            constant = c.std() < 1e-9   # canal uniforme : moments d'ordre 3 et 4 non définis
            canaux[nom] = {
                "mean": float(c.mean()),
                "std": float(c.std()),
                "skewness": 0.0 if constant else float(skew(c)),
                "kurtosis": 0.0 if constant else float(kurtosis(c)),
            }

        # 3. Histogramme en niveaux de gris
        hist = np.bincount(gray.ravel(), minlength=256).astype(np.float64)
        utilises = np.nonzero(hist)[0]
        plage = hist[utilises.min():utilises.max() + 1]

        # Cases vides à l'intérieur de la plage : effet « peigne »
        # typique d'un étirement de contraste ou d'une retouche
        zero_bins_ratio = float((plage == 0).mean())

        # Rugosité : variation de l'histogramme d'une case à l'autre
        h = hist / hist.sum()
        roughness = float(np.abs(np.diff(h, n=2)).sum())

        # 4. Corrélation entre pixels voisins
        corr_h = _correlation(gray[:, :-1], gray[:, 1:])
        corr_v = _correlation(gray[:-1, :], gray[1:, :])

        # 5. Corrélation entre canaux
        corr_rg = _correlation(rgb[:, :, 0], rgb[:, :, 1])
        corr_rb = _correlation(rgb[:, :, 0], rgb[:, :, 2])
        corr_gb = _correlation(rgb[:, :, 1], rgb[:, :, 2])

        # 6. Variance locale par blocs 8x8
        hb, wb = height // 8, width // 8
        blocs = gray[:hb * 8, :wb * 8].astype(np.float64)
        blocs = blocs.reshape(hb, 8, wb, 8).swapaxes(1, 2).reshape(hb, wb, 64)
        variances = blocs.var(axis=2).ravel()
        flat_blocks_ratio = float((variances < 2.0).mean())
        block_variance_cv = float(variances.std() / variances.mean()) if variances.mean() > 0 else 0.0

        # 7. Saturation
        saturation = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)[:, :, 1].astype(np.float64)

        # 8. Preuve visuelle : histogrammes des trois canaux
        evidence_path = None
        if save_evidence:
            output_dir = Path("preuves/statistical")
            output_dir.mkdir(parents=True, exist_ok=True)
            evidence_path = output_dir / f"{path.stem}_histogram.png"

            fig, ax = plt.subplots(figsize=(6, 3), dpi=100)
            for i, couleur in enumerate(("#c0392b", "#27ae60", "#2c3e80")):
                ax.plot(np.bincount(rgb[:, :, i].ravel(), minlength=256), color=couleur, linewidth=0.8)
            ax.set_xlim(0, 255)
            ax.set_xlabel("Valeur du pixel")
            ax.set_ylabel("Nombre de pixels")
            ax.set_title("Histogrammes R, V, B")
            fig.tight_layout()
            fig.savefig(evidence_path)
            plt.close(fig)
            evidence_path = str(evidence_path)

        return {
            "status": "SUCCESS",
            "filename": path.name,
            "width": int(width),
            "height": int(height),
            "channels": canaux,
            "gray_entropy": _entropie(hist),
            "histogram_zero_bins_ratio": zero_bins_ratio,
            "histogram_roughness": roughness,
            "neighbor_correlation_h": corr_h,
            "neighbor_correlation_v": corr_v,
            "channel_correlation_rg": corr_rg,
            "channel_correlation_rb": corr_rb,
            "channel_correlation_gb": corr_gb,
            "flat_blocks_ratio": flat_blocks_ratio,
            "block_variance_cv": block_variance_cv,
            "saturation_mean": float(saturation.mean()),
            "saturation_std": float(saturation.std()),
            "evidence_path": evidence_path,
            "explanation": (
                "Statistiques globales des pixels : moments par canal, "
                "entropie et régularité de l'histogramme, corrélations "
                "entre pixels voisins et entre canaux, homogénéité de la "
                "variance locale. Ces mesures décrivent l'image et ne "
                "constituent pas, seules, une preuve de manipulation."
            )
        }

    except Exception as error:
        return {
            "status": "ERROR",
            "error": str(error)
        }
