import zlib
from pathlib import Path

import cv2
import numpy as np
from scipy.stats import chi2


def _entropie_motifs(plan: np.ndarray) -> float:
    """Entropie des motifs 2x2 d'un plan de bits, normalisée entre 0 et 1.

    Un plan aléatoire utilise les 16 motifs de façon égale (valeur proche de 1) ;
    un plan structuré (contours, aplats) en utilise peu (valeur basse).
    """
    h, w = (plan.shape[0] // 2) * 2, (plan.shape[1] // 2) * 2
    p = plan[:h, :w]
    code = p[0::2, 0::2] * 8 + p[0::2, 1::2] * 4 + p[1::2, 0::2] * 2 + p[1::2, 1::2]
    freq = np.bincount(code.ravel(), minlength=16) / code.size
    freq = freq[freq > 0]
    return float(-(freq * np.log2(freq)).sum() / 4.0)


def _decrire_plan(plan: np.ndarray) -> dict:
    accord_h = float((plan[:, :-1] == plan[:, 1:]).mean())
    accord_v = float((plan[:-1, :] == plan[1:, :]).mean())
    octets = np.packbits(plan.ravel())
    compression = len(zlib.compress(octets.tobytes(), 6)) / max(len(octets), 1)
    return {
        "ones_ratio": float(plan.mean()),
        "neighbor_agreement": (accord_h + accord_v) / 2,
        "pattern_entropy": _entropie_motifs(plan),
        "compression_ratio": float(min(compression, 1.0)),
    }


def _test_paires(gray: np.ndarray) -> float:
    """Test du khi-deux sur les paires de valeurs (2k, 2k+1).

    Renvoie la p-value : proche de 1 quand les deux valeurs de chaque paire
    sont aussi fréquentes l'une que l'autre (LSB égalisé), proche de 0 sinon.
    """
    hist = np.bincount(gray.ravel(), minlength=256).astype(np.float64)
    pairs, impairs = hist[0::2], hist[1::2]
    attendu = (pairs + impairs) / 2
    garde = attendu > 5
    if garde.sum() < 2:
        return 1.0
    stat = float((((pairs - attendu) ** 2) / np.where(attendu > 0, attendu, 1))[garde].sum())
    return float(1 - chi2.cdf(stat, int(garde.sum()) - 1))


def analyze_bitplanes(file_path: str, save_evidence: bool = True) -> dict:
    """
    Analyse des plans de bits d'une image.

    Décompose l'image en niveaux de gris en 8 plans de bits et mesure, pour
    chacun, s'il ressemble à du bruit aléatoire ou à une structure. Dans une
    photo, les plans de poids faible sont quasi aléatoires (bruit du capteur) ;
    un traitement ou une génération peut y laisser des régularités.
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

        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        height, width = gray.shape

        # 2. Décomposition en 8 plans (0 = bit de poids faible)
        plans = [((gray >> k) & 1).astype(np.uint8) for k in range(8)]
        details = {f"plane_{k}": _decrire_plan(p) for k, p in enumerate(plans)}

        # 3. Synthèse sur les plans de poids faible
        lsb = details["plane_0"]
        lsb_randomness = float(np.mean([details["plane_0"]["pattern_entropy"],
                                        details["plane_1"]["pattern_entropy"]]))

        # Premier plan qui n'est plus aléatoire (accord entre voisins > 60 %)
        first_structured_plane = next(
            (k for k in range(8) if details[f"plane_{k}"]["neighbor_agreement"] > 0.60), 8
        )

        # 4. Cohérence des LSB entre canaux couleur
        b, g, r = (((image[:, :, i]) & 1) for i in range(3))
        lsb_channel_agreement = float(((r == g).mean() + (r == b).mean() + (g == b).mean()) / 3)

        # 5. Preuve visuelle : les 8 plans côte à côte
        evidence_path = None
        if save_evidence:
            output_dir = Path("preuves/bitplanes")
            output_dir.mkdir(parents=True, exist_ok=True)
            evidence_path = output_dir / f"{path.stem}_bitplanes.png"

            cote = 192
            vignettes = []
            for k, p in enumerate(plans):
                v = cv2.resize(p * 255, (cote, cote), interpolation=cv2.INTER_NEAREST)
                v = cv2.copyMakeBorder(v, 22, 2, 2, 2, cv2.BORDER_CONSTANT, value=255)
                cv2.putText(v, f"plan {k}", (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, 0, 1, cv2.LINE_AA)
                vignettes.append(v)
            grille = np.vstack([np.hstack(vignettes[:4]), np.hstack(vignettes[4:])])
            cv2.imwrite(str(evidence_path), grille)
            evidence_path = str(evidence_path)

        return {
            "status": "SUCCESS",
            "filename": path.name,
            "width": int(width),
            "height": int(height),
            "planes": details,
            "lsb_ones_ratio": lsb["ones_ratio"],
            "lsb_neighbor_agreement": lsb["neighbor_agreement"],
            "lsb_compression_ratio": lsb["compression_ratio"],
            "lsb_randomness": lsb_randomness,
            "first_structured_plane": int(first_structured_plane),
            "lsb_channel_agreement": lsb_channel_agreement,
            "pairs_chi2_pvalue": _test_paires(gray),
            "evidence_path": evidence_path,
            "explanation": (
                "Analyse des 8 plans de bits de l'image en niveaux de gris : "
                "proportion de 1, accord entre pixels voisins, entropie des "
                "motifs 2x2 et compressibilité de chaque plan. Un plan aléatoire "
                "a une entropie proche de 1 et un accord voisin proche de 0,5. "
                "Ces mesures ne constituent pas, seules, une preuve de manipulation."
            )
        }

    except Exception as error:
        return {
            "status": "ERROR",
            "error": str(error)
        }
